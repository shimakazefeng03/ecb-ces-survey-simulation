# ECB Drive coverage — December 23, 2026

The Columbia-account ECB folder and all eight subfolders were inspected through the browser. They contain 45 files:

| Area | Files | Local coverage |
|---|---:|---|
| Root reports | 10 | Fresh download; native History Window Report exported as DOCX |
| Code and notebook packages | 18 | Fresh recursive download, including calibration ZIP and processed macro notebook |
| Macro spreadsheets | 8 | Fresh download; original/completed/ECB/z-score versions retained separately |
| Baseline outputs | 3 | Fresh download, retained privately |
| Six/eleven-country questionnaire CSVs | 6 | Existing local source files; not downloaded again |

All 45 have local copies. Local SHA256 hashes, source IDs and paths are recorded in the private audit. Drive did not supply remote hashes, so this inventory is not proof of byte identity for the six reused CSVs. Their filenames and rounded displayed sizes agree. ZIP integrity was checked for the four fresh download archives. Colon-containing filenames were normalized by Drive during download.

The code audit confirmed that the prior macro regression, raw macro/history, static baseline and rolling baseline notebooks have byte-identical local copies. The processed macro notebook, calibration archive, several report PDFs and four macro spreadsheet filenames had no exact-name local match before this download. Same-name ZIP packages had multiple local versions, so the freshly downloaded Drive package is retained separately.

Raw downloads, questionnaire records, API responses, macro workbooks and third-party report files remain outside this public repository. New source notebooks are published without saved outputs. File ownership is supporting evidence for the user-confirmed contribution map, not proof of exclusive authorship.
