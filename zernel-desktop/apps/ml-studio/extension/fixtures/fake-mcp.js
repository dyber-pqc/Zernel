// Copyright (C) 2026 Dyber, Inc.
'use strict';

// Stands in for `zernel mcp` in tests: answers the protocol on standard
// input and output. How it behaves is chosen by its first argument.
const how = process.argv[2] ?? 'good';
if (how === 'old') {
    process.stderr.write("error: unrecognized subcommand 'mcp'\n");
    process.exit(2);
}
let rest = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', (text) => {
    rest += text;
    let end;
    while ((end = rest.indexOf('\n')) !== -1) {
        const line = rest.slice(0, end);
        rest = rest.slice(end + 1);
        if (line.trim() === '') {
            continue;
        }
        const message = JSON.parse(line);
        if (message.id === undefined) {
            continue;
        }
        const reply = (result) => process.stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: message.id, result })}\n`);
        if (message.method === 'initialize') {
            process.stderr.write(`asked for ${message.params.protocolVersion}\n`);
            reply({ protocolVersion: message.params.protocolVersion, capabilities: { tools: {} }, serverInfo: { name: 'fake', version: '1' } });
        } else if (message.method === 'tools/list') {
            reply({ tools: [{ name: 'get_run', description: 'Look at a run', inputSchema: { type: 'object' } }, { name: 'bad name!', description: '' }] });
        } else if (message.method === 'tools/call') {
            const { name, arguments: args } = message.params;
            if (how === 'crash') {
                process.exit(3);
            }
            if (how === 'slow') {
                continue;
            }
            if (args.run_id === 'none') {
                reply({ content: [{ type: 'text', text: 'There is no run none.' }], isError: true });
            } else {
                reply({ content: [{ type: 'text', text: `${name} of ${args.run_id}` }, { type: 'image', data: '' }], isError: false });
            }
        } else {
            process.stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: message.id, error: { code: -32601, message: 'Method not found' } })}\n`);
        }
    }
});
