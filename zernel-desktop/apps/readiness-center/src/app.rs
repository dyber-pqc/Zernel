// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! The window: a header strip, a navigation pane and the page beside it,
//! and the two dialogs that go with a change to the machine.

use crate::data::{Backend, Failure, Reply, Request, Snapshot};
use crate::pages;
use crate::theme;
use crate::widgets;
use egui::{Align, Color32, Layout, Margin, Pos2, Rect, Rounding, Sense, Stroke, Ui};
use zernel_pqcd::fix::{Fix, Outcome, Scope};
use zernel_pqcd::model::Finding;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Page {
    Dashboard,
    Findings,
    /// The findings of one area: "SSH", "TLS", ...
    Area(String),
    Inventory,
    Changes,
}

impl Page {
    pub fn title(&self) -> &str {
        match self {
            Page::Dashboard => "Dashboard",
            Page::Findings => "All Findings",
            Page::Area(area) => area,
            Page::Inventory => "Keys and Certificates",
            Page::Changes => "Changes",
        }
    }
}

/// Which findings a list shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Show {
    All,
    /// Not protected, and Zernel has a fix.
    Fixable,
    /// Not protected, and nothing can be done yet.
    Waiting,
    Protected,
}

impl Show {
    pub fn matches(self, finding: &Finding) -> bool {
        let open = !finding.status.is_protected();
        match self {
            Show::All => true,
            Show::Fixable => open && finding.fix.is_some(),
            Show::Waiting => open && finding.waiting_on.is_some(),
            Show::Protected => !open,
        }
    }
}

/// What the user has chosen to look at.
pub struct View {
    pub page: Page,
    pub show: Show,
    pub filter: String,
    /// The finding whose details are open, by id.
    pub selected: Option<String>,
    pub asset_filter: String,
}

/// What a page asks the window to do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    Go(Page),
    Scan,
    /// Open a list of findings with a filter.
    List(Show),
    /// Open one finding in its area.
    Open {
        area: String,
        finding: String,
    },
    /// Ask before applying (true) or taking out (false) a fix.
    Confirm {
        fix: String,
        apply: bool,
    },
    Copy(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Busy {
    Loading,
    Scanning,
    Applying,
    Reverting,
}

impl Busy {
    fn words(&self) -> &'static str {
        match self {
            Busy::Loading => "Reading the report",
            Busy::Scanning => "Scanning this machine",
            Busy::Applying => "Applying the fix: waiting for the service",
            Busy::Reverting => "Taking the fix out: waiting for the service",
        }
    }
}

pub struct App {
    backend: Backend,
    data: Snapshot,
    view: View,
    busy: Option<Busy>,
    failure: Option<Failure>,
    /// What the last change did, until it is dismissed.
    outcome: Option<Outcome>,
    /// The fix being asked about, and whether to apply it.
    confirm: Option<(Fix, bool)>,
}

impl App {
    pub fn new(creation: &eframe::CreationContext<'_>) -> App {
        theme::install(&creation.egui_ctx);
        let ctx = creation.egui_ctx.clone();
        let backend = Backend::start(move || ctx.request_repaint());
        backend.send(Request::Load);
        App {
            backend,
            data: Snapshot::default(),
            view: View {
                page: Page::Dashboard,
                show: Show::All,
                filter: String::new(),
                selected: None,
                asset_filter: String::new(),
            },
            busy: Some(Busy::Loading),
            failure: None,
            outcome: None,
            confirm: None,
        }
    }

    fn request(&mut self, request: Request) {
        if self.busy.is_some() {
            return;
        }
        self.busy = Some(match &request {
            Request::Load => Busy::Loading,
            Request::Scan => Busy::Scanning,
            Request::Apply(_) => Busy::Applying,
            Request::Revert(_) => Busy::Reverting,
        });
        self.failure = None;
        self.backend.send(request);
    }

    fn receive(&mut self) {
        while let Ok(reply) = self.backend.replies.try_recv() {
            match reply {
                Reply::Snapshot(snapshot) => {
                    self.data = snapshot;
                    self.busy = None;
                }
                Reply::Changed(outcome) => self.outcome = Some(outcome),
                Reply::Failed(failure) => {
                    self.failure = Some(failure);
                    self.busy = None;
                }
            }
        }
    }

    fn act(&mut self, ctx: &egui::Context, action: Action) {
        match action {
            Action::Go(page) => {
                if self.view.page != page {
                    self.view.selected = None;
                    self.view.filter.clear();
                    self.view.show = Show::All;
                }
                self.view.page = page;
            }
            Action::Scan => self.request(Request::Scan),
            Action::List(show) => {
                self.view.page = Page::Findings;
                self.view.show = show;
                self.view.filter.clear();
                self.view.selected = None;
            }
            Action::Open { area, finding } => {
                self.view.page = Page::Area(area);
                self.view.show = Show::All;
                self.view.filter.clear();
                self.view.selected = Some(finding);
            }
            Action::Confirm { fix, apply } => {
                self.confirm = self
                    .data
                    .fixes
                    .iter()
                    .find(|known| known.id == fix)
                    .cloned()
                    .map(|fix| (fix, apply));
            }
            Action::Copy(text) => ctx.copy_text(text),
        }
    }

    /// The areas of the report, in the order the service lists them.
    fn areas(&self) -> Vec<(String, usize)> {
        let mut areas: Vec<(String, usize)> = Vec::new();
        for finding in self.data.report.iter().flat_map(|report| &report.findings) {
            match areas.iter_mut().find(|(name, _)| *name == finding.area) {
                Some((_, count)) => *count += 1,
                None => areas.push((finding.area.clone(), 1)),
            }
        }
        areas
    }

    fn fixable(&self) -> usize {
        self.data
            .report
            .iter()
            .flat_map(|report| &report.findings)
            .filter(|finding| Show::Fixable.matches(finding))
            .count()
    }

    fn header(&mut self, ctx: &egui::Context, actions: &mut Vec<Action>) {
        egui::TopBottomPanel::top("header")
            .exact_height(theme::HEADER_HEIGHT)
            .frame(egui::Frame::none())
            .show(ctx, |ui| {
                let rect = ui.max_rect();
                theme::fill_gradient(ui.painter(), rect, Rounding::ZERO, theme::HEADER_STRIP);
                ui.painter().line_segment(
                    [rect.left_bottom(), rect.right_bottom()],
                    Stroke::new(1.0_f32, theme::BORDER),
                );
                ui.allocate_new_ui(
                    egui::UiBuilder::new().max_rect(rect.shrink2(egui::vec2(20.0, 0.0))),
                    |ui| {
                        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 7.0;
                            ui.label(
                                egui::RichText::new("Readiness Center")
                                    .font(theme::light(theme::TITLE))
                                    .color(theme::HEADING),
                            );
                            ui.label(
                                egui::RichText::new(">")
                                    .font(theme::regular(theme::TITLE))
                                    .color(theme::rgb(0x6b7f8e)),
                            );
                            ui.label(
                                egui::RichText::new(self.view.page.title())
                                    .font(theme::semibold(theme::TITLE))
                                    .color(theme::NAV_SELECTED_TEXT),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.spacing_mut().item_spacing.x = 10.0;
                                let idle = self.busy.is_none();
                                if widgets::button_if(ui, idle, false, "Scan now").clicked() {
                                    actions.push(Action::Scan);
                                }
                                if flag_button(ui, self.fixable()).clicked() {
                                    actions.push(Action::List(Show::Fixable));
                                }
                                if let Some(busy) = &self.busy {
                                    ui.label(
                                        egui::RichText::new(busy.words())
                                            .font(theme::regular(theme::UI))
                                            .color(theme::TEXT_MUTED),
                                    );
                                    ui.add(egui::Spinner::new().size(16.0).color(theme::BAR_FILL));
                                }
                            });
                        });
                    },
                );
            });
    }

    fn navigation(&mut self, ctx: &egui::Context, actions: &mut Vec<Action>) {
        egui::SidePanel::left("navigation")
            .exact_width(theme::NAV_WIDTH)
            .resizable(false)
            .frame(egui::Frame::none())
            .show(ctx, |ui| {
                let rect = ui.max_rect();
                theme::fill_gradient(ui.painter(), rect, Rounding::ZERO, theme::NAV_PANE);
                ui.painter().line_segment(
                    [rect.right_top(), rect.right_bottom()],
                    Stroke::new(1.0_f32, theme::BORDER),
                );
                let inner = Rect::from_min_max(
                    rect.min + egui::vec2(10.0, 14.0),
                    rect.max - egui::vec2(11.0, 12.0),
                );
                ui.allocate_new_ui(egui::UiBuilder::new().max_rect(inner), |ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    let findings = self
                        .data
                        .report
                        .as_ref()
                        .map(|report| report.findings.len());
                    let assets = self.data.report.as_ref().map(|report| report.assets.len());
                    let counted = |name: &str, count: Option<usize>| match count {
                        Some(count) => format!("{name} ({count})"),
                        None => name.to_string(),
                    };
                    let mut entry = |ui: &mut Ui, words: &str, page: Page| {
                        if widgets::nav_item(ui, words, self.view.page == page).clicked() {
                            actions.push(Action::Go(page));
                        }
                    };
                    entry(ui, "Dashboard", Page::Dashboard);
                    entry(ui, &counted("All Findings", findings), Page::Findings);
                    for (area, count) in self.areas() {
                        entry(ui, &counted(&area, Some(count)), Page::Area(area.clone()));
                    }
                    entry(
                        ui,
                        &counted("Keys and Certificates", assets),
                        Page::Inventory,
                    );
                    entry(ui, "Changes", Page::Changes);

                    ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        let service = if !self.data.direct {
                            "Readiness service: running"
                        } else {
                            "Readiness service: not running"
                        };
                        if self.data.report.is_some() {
                            widgets::small(ui, service);
                        }
                        if let Some(report) = &self.data.report {
                            widgets::small(ui, &format!("Machine: {}", report.hostname));
                        }
                    });
                });
            });
    }

    /// What applies to every page: a failure, the result of a change, and
    /// the note that the service is not there.
    fn notices(&mut self, ui: &mut Ui) {
        let rounding = Rounding::same(theme::RADIUS_CARD);
        let margin = Margin::symmetric(16.0, 11.0);
        let mut dismiss_failure = false;
        if let Some(failure) = &self.failure {
            widgets::gradient_frame(
                ui,
                theme::ERROR,
                Some(theme::ERROR_BORDER),
                rounding,
                margin,
                |ui| {
                    ui.horizontal(|ui| {
                        ui.set_width(ui.available_width());
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            dismiss_failure = widgets::button(ui, "Dismiss").clicked();
                            ui.with_layout(
                                Layout::left_to_right(Align::Center).with_main_wrap(true),
                                |ui| {
                                    let words = if failure.denied {
                                        failure.message.clone()
                                    } else {
                                        format!(
                                            "{} did not work. {}",
                                            failure.doing, failure.message
                                        )
                                    };
                                    ui.label(
                                        egui::RichText::new(words)
                                            .font(theme::regular(theme::BODY))
                                            .color(theme::ERROR_TEXT),
                                    );
                                },
                            );
                        });
                    });
                },
            );
            ui.add_space(10.0);
        }
        if dismiss_failure {
            self.failure = None;
        }

        let mut dismiss_outcome = false;
        if let Some(outcome) = &self.outcome {
            widgets::gradient_frame(
                ui,
                theme::GOOD,
                Some(theme::GOOD_BORDER),
                rounding,
                margin,
                |ui| {
                    ui.horizontal(|ui| {
                        ui.set_width(ui.available_width());
                        ui.with_layout(Layout::right_to_left(Align::Min), |ui| {
                            dismiss_outcome = widgets::button(ui, "Dismiss").clicked();
                            ui.with_layout(Layout::top_down(Align::Min), |ui| {
                                ui.label(
                                    egui::RichText::new(&outcome.message)
                                        .font(theme::semibold(theme::BODY))
                                        .color(theme::GOOD_TEXT),
                                );
                                for step in &outcome.steps {
                                    ui.label(
                                        egui::RichText::new(step)
                                            .font(theme::regular(theme::UI))
                                            .color(theme::GOOD_TEXT),
                                    );
                                }
                            });
                        });
                    });
                },
            );
            ui.add_space(10.0);
        }
        if dismiss_outcome {
            self.outcome = None;
        }

        if self.data.direct && self.data.report.is_some() {
            widgets::gradient_frame(
                ui,
                theme::NOTICE,
                Some(theme::NOTICE_BORDER),
                rounding,
                margin,
                |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                    egui::RichText::new(
                        "The readiness service (zernel-pqcd) is not running on this machine. This scan was made directly with your own rights: it is not kept, it cannot read what only an administrator can, and fixes cannot be applied from this window.",
                    )
                    .font(theme::regular(theme::BODY))
                    .color(theme::NOTICE_TEXT),
                );
                },
            );
            ui.add_space(10.0);
        }
    }

    /// Ask before a change, saying what it does and what it may break.
    fn confirmation(&mut self, ctx: &egui::Context) {
        let Some((fix, apply)) = self.confirm.clone() else {
            return;
        };
        // Everything behind the question is dimmed and does not react.
        egui::Area::new(egui::Id::new("dim"))
            .order(egui::Order::Middle)
            .fixed_pos(Pos2::ZERO)
            .show(ctx, |ui| {
                let screen = ctx.screen_rect();
                ui.allocate_rect(screen, Sense::click());
                ui.painter()
                    .rect_filled(screen, 0.0, Color32::from_black_alpha(90));
            });
        let mut decided: Option<bool> = None;
        egui::Window::new("confirm")
            .title_bar(false)
            .collapsible(false)
            .resizable(false)
            .order(egui::Order::Foreground)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .fixed_size([560.0, 0.0])
            .frame(
                egui::Frame::none()
                    .fill(theme::SURFACE)
                    .stroke(Stroke::new(1.0_f32, theme::BORDER))
                    .rounding(Rounding::same(theme::RADIUS_CARD))
                    .inner_margin(Margin::same(22.0))
                    .shadow(egui::Shadow {
                        offset: egui::vec2(0.0, 12.0),
                        blur: 36.0,
                        spread: 0.0,
                        color: Color32::from_black_alpha(90),
                    }),
            )
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing.y = 8.0;
                widgets::caption(ui, if apply { "Apply this fix" } else { "Take this fix out" }, theme::TEXT_MUTED);
                ui.label(egui::RichText::new(&fix.title).font(theme::semibold(theme::SECTION)).color(theme::HEADING));
                if apply {
                    widgets::label(ui, &fix.description);
                    ui.add_space(4.0);
                    widgets::strong(ui, "What it changes");
                    for change in &fix.changes {
                        ui.horizontal_top(|ui| {
                            widgets::label(ui, "-");
                            ui.add(egui::Label::new(egui::RichText::new(change).font(theme::regular(theme::BODY))).wrap());
                        });
                    }
                    ui.add_space(4.0);
                    widgets::gradient_frame(
                        ui,
                        theme::NOTICE,
                        Some(theme::NOTICE_BORDER),
                        Rounding::same(theme::RADIUS_BUTTON),
                        Margin::symmetric(12.0, 9.0),
                        |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(egui::RichText::new("What may stop working").font(theme::semibold(theme::BODY)).color(theme::NOTICE_TEXT));
                            ui.add(
                                egui::Label::new(egui::RichText::new(&fix.risk).font(theme::regular(theme::BODY)).color(theme::NOTICE_TEXT))
                                    .wrap(),
                            );
                        },
                    );
                    widgets::muted(ui, &format!("It can be taken out again here, or with: {}", fix.revert_command));
                } else {
                    widgets::label(ui, "The file this fix wrote is removed, and the settings from before the fix apply again.");
                }
                widgets::muted(ui, "You will be asked for an administrator's password.");
                ui.add_space(6.0);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if widgets::primary_button(ui, if apply { "Apply fix" } else { "Take out" }).clicked() {
                        decided = Some(true);
                    }
                    if widgets::button(ui, "Cancel").clicked() || ui.input(|input| input.key_pressed(egui::Key::Escape)) {
                        decided = Some(false);
                    }
                });
            });
        match decided {
            Some(true) => {
                self.confirm = None;
                self.outcome = None;
                self.request(if apply {
                    Request::Apply(fix.id)
                } else {
                    Request::Revert(fix.id)
                });
            }
            Some(false) => self.confirm = None,
            None => {}
        }
    }
}

/// The flag in the header: how many findings have a fix waiting.
fn flag_button(ui: &mut Ui, count: usize) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(egui::vec2(36.0, 32.0), Sense::click());
    let words = match count {
        0 => "No fixes waiting".to_string(),
        1 => "1 finding has a fix waiting".to_string(),
        n => format!("{n} findings have a fix waiting"),
    };
    response.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, &words));
    if ui.is_rect_visible(rect) {
        let stops = if response.hovered() {
            theme::BUTTON_HOVER
        } else {
            theme::BUTTON
        };
        theme::panel(
            ui.painter(),
            rect,
            Rounding::same(theme::RADIUS_BUTTON),
            stops,
            theme::BORDER,
        );
        let fill = if count > 0 {
            theme::rgb(0xffc35a)
        } else {
            theme::rgb(0xdde7ee)
        };
        widgets::flag(
            ui.painter(),
            Rect::from_center_size(rect.center(), egui::vec2(16.0, 16.0)),
            fill,
            theme::rgb(0x6b4810),
        );
        if count > 0 {
            let centre = rect.right_top() + egui::vec2(-3.0, 3.0);
            ui.painter()
                .circle_filled(centre, 9.0, theme::rgb(0xb5402a));
            ui.painter().text(
                centre,
                egui::Align2::CENTER_CENTER,
                count.min(99).to_string(),
                theme::bold(11.0),
                Color32::WHITE,
            );
        }
    }
    response
        .on_hover_text(words)
        .on_hover_cursor(egui::CursorIcon::PointingHand)
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.receive();
        let mut actions = Vec::new();
        self.header(ctx, &mut actions);
        self.navigation(ctx, &mut actions);
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(theme::CONTENT_BG))
            .show(ctx, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        egui::Frame::none()
                            .inner_margin(Margin::symmetric(24.0, 20.0))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                self.notices(ui);
                                if self.data.report.is_none() {
                                    if self.busy.is_some() {
                                        widgets::empty(
                                            ui,
                                            "Reading the report",
                                            "Asking the readiness service about this machine.",
                                        );
                                    } else {
                                        widgets::empty(
                                            ui,
                                            "No report",
                                            "The machine could not be scanned. Try Scan now.",
                                        );
                                    }
                                    return;
                                }
                                let fixes_usable = !self.data.direct && self.busy.is_none();
                                match self.view.page.clone() {
                                    Page::Dashboard => {
                                        pages::dashboard::show(ui, &self.data, &mut actions)
                                    }
                                    Page::Findings => pages::findings::show(
                                        ui,
                                        &self.data,
                                        &mut self.view,
                                        None,
                                        fixes_usable,
                                        &mut actions,
                                    ),
                                    Page::Area(area) => pages::findings::show(
                                        ui,
                                        &self.data,
                                        &mut self.view,
                                        Some(&area),
                                        fixes_usable,
                                        &mut actions,
                                    ),
                                    Page::Inventory => {
                                        pages::inventory::show(ui, &self.data, &mut self.view)
                                    }
                                    Page::Changes => pages::changes::show(ui, &self.data),
                                }
                            });
                    });
            });
        self.confirmation(ctx);
        for action in actions {
            self.act(ctx, action);
        }
    }
}

/// Fixes that the daemon applies, as opposed to those a user runs.
pub fn is_system(fix: &Fix) -> bool {
    fix.scope == Scope::System
}
