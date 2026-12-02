> **DRAFT OUTLINE. For completion with CYRKIL's DPO / lawyer. Not legal advice.** Follows GDPR Art. 35 and the CNIL PIA method.

# Data Protection Impact Assessment (DPIA): Wakeel

## 0. Why a DPIA is required
New technology (AI-generated likeness and voice), systematic recording of conversations, possible biometric-adjacent data (voice and face models of the principal), and cross-border business participants.

## 1. Description of the processing
- **Purpose(s):** supervised representation of the principal in meetings, live transcription and translation, records and minutes.
- **Data subjects:** principal, authorized operators, external meeting participants.
- **Data:** principal face/voice recordings and models; participant audio/video, transcripts, translations, names, meeting metadata; audit log (utterances, approvals).
- **Systems and flows:** see `docs/adr/0001-architecture.md`. Local GPU STT; Azure AI Foundry / AI Speech in [EU region]; Redis, Postgres; n8n (pre/post meeting only).
- **Processors and locations:** [list]. No transfers outside the EEA.
- **Retention:** [per data category].

## 2. Necessity and proportionality
- **Legal basis per purpose:**
  - principal: consent (Art. 6(1)(a)), plus Art. 9 if the voice/face models are biometric data used for identification [to assess].
  - participants: consent.
  - audit log: [legitimate interest / legal obligation].
- Data minimization: what is not stored (e.g. live audio when recording is refused).
- Information to data subjects: `disclosure-lines.md`, `participant-recording-notice.md`.
- Rights handling, including revocation of the principal's likeness (`principal-consent-form.md`, section 4).
- AI Act position: transparency obligations (Art. 50); prohibited practices excluded by design (Art. 5(1)(f) emotion recognition in the workplace); risk classification [to assess].

## 3. Risks (likelihood × severity, before and after measures)
| # | Risk | Source | Measures |
|---|---|---|---|
| R1 | Misuse of the principal's likeness/voice (impersonation, deepfake) | stolen model or credentials, insider | consent-gated runtime check, approval gate, EU-only Azure, key vault, access logs, revocation kill-switch |
| R2 | AI makes an unauthorized commitment | model error, gate bypass | gate as the only path to TTS, tested; audit log with approver |
| R3 | Participants unaware they talk to an AI | missing disclosure | mandatory first utterance, logged |
| R4 | Recording without consent | consent flow failure | default recording off; per-participant consent record |
| R5 | Transcript or recording breach | storage, n8n, logs | encryption at rest, RBAC, minimal n8n data, retention jobs |
| R6 | Transfer outside the EU | misconfigured region, processor sub-processing | region policy, processor contracts (DPA), review |
| R7 | Inaccurate transcription or translation misrepresents someone | ASR/MT errors, especially Arabic dialects and code-switching | WER monitoring (`eval/`), human review, corrections |
| R8 | Function creep to emotion or lie analysis | feature requests | principle 6 in docs/PRINCIPLES.md, review gate |

## 4. Measures summary and residual risk
[table]

## 5. Consultation
- DPO opinion: [ ]
- Data subjects' views (sample of partners): [ ]
- Prior consultation with the CNIL needed (Art. 36)? [ ]

## 6. Sign-off and review
Owner: [ ]. Approved by: [ ]. Date: [ ]. Next review: before Phase 4 (voice + avatar), and before any pilot.
