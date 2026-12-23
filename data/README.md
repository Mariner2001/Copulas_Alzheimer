# Data folder (empty on purpose)

ADNI data are **not distributed** with this repository: the ADNI Data Use Agreement does not allow
it. Request access at <https://ida.loni.usc.edu>.

Put these files here and run `src/00_extract_adnimerge2.R` and then `src/01_merge.py`:

| File | Where to find it on the ADNI site |
|---|---|
| `ADNIMERGE2_*.tar.gz` (R package, version 0.1.1) | Study Data → Study Info → Data & Database |
| `UCSFFSX51_11_08_19_*.csv` | Imaging → MR Image Analysis |
| `UCBERKELEY_AMY_6MM_*.csv` | Imaging → PET Image Analysis |
| `UCBERKELEYFDG_8mm_02_17_23_*.csv` | Imaging → PET Image Analysis |

The names end with the date of the download. The article used files downloaded on 7 August 2026.
`UWNPSYCHSUM`, `ARM`, `ADSL` and `UPENNBIOMK_ROCHE_ELECSYS` are read from the ADNIMERGE2 package.

Everything written to this folder (`adsl.csv`, `arm.csv`, `uwnp.csv`, `csf_elecsys.csv`,
`adni_eligible.csv`, `adni_merged.csv`, `sa_*`) holds data of individual participants and must not be
committed or shared.
