# Evaluation datasets and licenses

Three tiers, always reported separately and never pooled (`eval/run.py`):

| Tier | What | Valid for decisions? |
|---|---|---|
| `cyrkil-recorded` | our own consented meeting recordings (per-participant tracks) | **yes**: the target distribution |
| `public-benchmark` | permissively licensed public corpora, below | a baseline only: read speech, not meetings |
| `synthetic` | TTS clips and test fixtures | **no**: plumbing checks, marked NOT VALID |

**Inclusion rule:** a public dataset joins only if its license is clearly permissive for our use (internal evaluation by a company), its provenance is clear, and its terms of use are acceptable. Downloads go to `eval/data/public/` (gitignored, never committed). Licenses were checked on 2026-12-02 from the dataset cards; re-check before publishing any numbers.

## Included
| Dataset | Subsets | License | Notes |
|---|---|---|---|
| **FLEURS** (`google/fleurs`) | `ar_eg`, `fr_fr`, `en_us` test, ~30 min each, seed 13, one recording per sentence | CC-BY-4.0 (attribution: Conneau et al., 2022, arXiv:2205.12446) | Read Wikipedia sentences. **`ar_eg` is MSA read by Egyptian speakers, not Egyptian dialect**, so it is labelled `ar/msa-read`. |

## Pending your decision (not downloaded)
| Dataset | License | Why it's pending |
|---|---|---|
| **Common Voice** (ar, fr, en) | CC0-1.0 | Since Oct 2025 it is only distributed through the **Mozilla Data Collective**, which needs an account and acceptance of its terms (including not trying to identify speakers). That acceptance is yours to give. Third-party Hugging Face mirrors (e.g. `fsicoli/common_voice_19_0`) are not used: their provenance is unverified. |
| **MASC** (`pain/MASC`), dialectal Arabic, 1,000 h | CC-BY-4.0 | Crawled from YouTube, so the license on the source audio is unclear. Access asks you to agree not to identify speakers. The Hugging Face release has **no dialect labels** (only video id and clean/noisy), so it can't give the per-dialect breakdown. |

## Excluded (not clearly permissive)
| Dataset | License | Reason |
|---|---|---|
| Casablanca (`UBC-NLP/Casablanca`), 8 Arabic dialects | CC-BY-NC-ND-4.0 | NonCommercial + NoDerivatives |
| Mixat (Emirati Arabic–English code-switching) | CC-BY-NC-SA-4.0 (`sqrk/mixat-tri`); official repo gated | NonCommercial |
| `MohamedRashad/arabic-english-code-switching` | GPL | Copyleft license on data; not clearly permissive |
| MGB-2/3/5, QASR (QCRI) | restricted research licenses | Not open |
| Assorted third-party dialect re-uploads (Darija, Tunisian, Levantine, Egyptian) | various / unstated | Unverified provenance or missing license |

**Gap:** no clearly permissive, provenance-clean corpus covers **dialectal Arabic** or **Arabic↔French/English code-switching** with labels. Those numbers will come from the `cyrkil-recorded` tier.
