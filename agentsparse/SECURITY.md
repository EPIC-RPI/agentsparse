# Security

AgentSparse runs vendor tools, simulators and FPGA card jobs on the host it is installed
on, and it loads bitstreams onto a card. It is experimental research tooling: run it on a
machine and a card you control, never on a shared production host.

Card safety: a bitstream with a wedged AXI burst can hang the card until it is reset;
`asp` serialises card access through a lock file and refuses a run without one
([`docs/getting-started.md`](docs/getting-started.md), "Card procedure").

To report a security problem, open an issue at
<https://github.com/EPIC-RPI/agentsparse/issues> with a description and, if you can, the
command that shows it. If the details should not be public, say only that in the issue and
ask for a private channel. We will acknowledge it as soon as we can; there is no
response-time guarantee.
