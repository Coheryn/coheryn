# Security Policy

Coheryn is pre-1.0 software and must not yet be trusted with production or uniquely valuable data.

Please report suspected vulnerabilities privately to `security@coheryn.org`. Do not open a public issue for an exploitable file-parser, authorization, encryption, provider-secret, or remote-code-execution defect. Include the affected version, reproduction, impact, and any proposed mitigation. The project will acknowledge a complete report, coordinate remediation, and credit reporters who want recognition.

Security invariants include authorization before semantic retrieval or model transmission, derived-state classification inheritance, authenticated encryption through reviewed libraries, bounds-checked persistent decoding, and panic containment at FFI/server boundaries.
