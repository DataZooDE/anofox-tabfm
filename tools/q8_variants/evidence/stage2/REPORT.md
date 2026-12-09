# Stage 2 q8 acceptance results

Linux SQL, fresh processes in AB/BA/AB order; medians of three samples per arm.
A = fp32; B = packed candidate. B includes local manifest registration.
macOS arm64 and Windows amd64 evidence is unavailable: no candidate is approved.

Each task: 384 held-out queries across linear, interaction and radial datasets;
contexts 128, 128 and 1,024; seeds 202612081, 202612082 and 202612083.
The corpus and fp32 predictions were committed before production changes.

| Variant | fp32 / q8 weight bytes | Flips / 384 | Worst absolute RMSE delta % | Max dprob | Shipped |
|---|---:|---:|---:|---:|---|
| tabdpt-q8 | 254,098,072 / 135,949,728 | 2 | 1.136714 | 0.094277214 | no |
| tabdpt-v1-3-q8 | 252,233,296 / 134,410,112 | 1 | 1.466805 | 0.060659668 | no |
| orion-bix-q8 | 108,241,488 / 58,234,432 | 3 | n/a | 0.079142229 | no |
| mitra-q8 | 605,401,044 / 161,909,340 | 1 | 2.232896 | 0.025061339 | no |
| kumo-tabular-large-q8 | 1,717,537,116 / 925,083,060 | 0 | 0.621521 | 0.055711732 | no |

Weight totals deduplicate identical task payloads by SHA-256. Full artifact sizes and hashes are in the staging manifest.

| Variant | Task / dataset | RMSE fp32 → q8 | Flips | Max dprob | RSS bytes fp32 → q8 | Seconds fp32 → q8 | Linux case passes |
|---|---|---|---:|---:|---:|---:|---|
| tabdpt-q8 | classification / linear | n/a | 0 | 0.06293744592671913 | 339087360 → 219193344 | 1.238322 → 1.319635 | False |
| tabdpt-q8 | classification / interaction | n/a | 2 | 0.05981241444961116 | 334741504 → 219525120 | 1.396516 → 1.475541 | False |
| tabdpt-q8 | classification / radial | n/a | 0 | 0.09427721426473079 | 358203392 → 237129728 | 5.444352 → 6.143335 | False |
| tabdpt-q8 | regression / linear | 0.560175178 → 0.563201756 | n/a | n/a | 338833408 → 212639744 | 1.453982 → 1.426890 | False |
| tabdpt-q8 | regression / interaction | 0.596007148 → 0.589611319 | n/a | n/a | 330530816 → 225427456 | 1.303879 → 1.178196 | False |
| tabdpt-q8 | regression / radial | 0.463346085 → 0.468613003 | n/a | n/a | 368832512 → 243318784 | 5.292710 → 5.170347 | False |
| tabdpt-v1-3-q8 | classification / linear | n/a | 0 | 0.05566313381140087 | 335163392 → 222445568 | 1.216529 → 1.229454 | False |
| tabdpt-v1-3-q8 | classification / interaction | n/a | 1 | 0.03996029774753407 | 339193856 → 216244224 | 1.009553 → 1.174122 | False |
| tabdpt-v1-3-q8 | classification / radial | n/a | 0 | 0.060659668376074505 | 353624064 → 238419968 | 3.933985 → 5.242595 | False |
| tabdpt-v1-3-q8 | regression / linear | 0.523869567 → 0.52257015 | n/a | n/a | 328896512 → 209965056 | 2.084419 → 1.530621 | False |
| tabdpt-v1-3-q8 | regression / interaction | 0.616882413 → 0.607833953 | n/a | n/a | 325464064 → 214179840 | 0.758981 → 1.055828 | False |
| tabdpt-v1-3-q8 | regression / radial | 0.450462712 → 0.447870568 | n/a | n/a | 353095680 → 236376064 | 4.006811 → 5.290667 | False |
| orion-bix-q8 | classification / linear | n/a | 0 | 0.050402591722021384 | 241561600 → 189661184 | 0.872591 → 0.758058 | True |
| orion-bix-q8 | classification / interaction | n/a | 3 | 0.06340481453197944 | 222527488 → 210718720 | 0.637466 → 1.175854 | False |
| orion-bix-q8 | classification / radial | n/a | 0 | 0.07914222946181221 | 431521792 → 294363136 | 3.675217 → 3.095361 | True |
| mitra-q8 | classification / linear | n/a | 0 | 0.023963088621993256 | 406491136 → 278532096 | 5.891334 → 9.024062 | False |
| mitra-q8 | classification / interaction | n/a | 0 | 0.015017216280199919 | 402391040 → 264675328 | 6.753094 → 8.074913 | False |
| mitra-q8 | classification / radial | n/a | 1 | 0.025061339005382433 | 513916928 → 379027456 | 33.728079 → 43.823423 | False |
| mitra-q8 | regression / linear | 0.74376881 → 0.727161223 | n/a | n/a | 396963840 → 256372736 | 3.297085 → 4.196480 | False |
| mitra-q8 | regression / interaction | 0.947306038 → 0.950784878 | n/a | n/a | 406020096 → 270475264 | 3.264512 → 4.109348 | False |
| mitra-q8 | regression / radial | 0.5150086 → 0.519542117 | n/a | n/a | 499838976 → 381194240 | 18.041880 → 27.087565 | False |
| kumo-tabular-large-q8 | classification / linear | n/a | 0 | 0.03199086091733383 | 997199872 → 746295296 | 2.426207 → 2.760908 | False |
| kumo-tabular-large-q8 | classification / interaction | n/a | 0 | 0.04726179745540238 | 1013956608 → 747847680 | 2.258127 → 2.663655 | False |
| kumo-tabular-large-q8 | classification / radial | n/a | 0 | 0.05571173185808964 | 1153777664 → 910757888 | 10.965010 → 12.198497 | False |
| kumo-tabular-large-q8 | regression / linear | 0.460350818 → 0.45748964 | n/a | n/a | 1027620864 → 766881792 | 2.211501 → 2.562017 | False |
| kumo-tabular-large-q8 | regression / interaction | 0.505508052 → 0.506075742 | n/a | n/a | 1021554688 → 761073664 | 2.226186 → 2.548024 | False |
| kumo-tabular-large-q8 | regression / radial | 0.444450703 → 0.443631382 | n/a | n/a | 1162002432 → 902721536 | 11.595715 → 12.914310 | False |

## Rejection reasons

- tabdpt-q8: classification/linear: seconds; classification/interaction: quality; classification/interaction: seconds; classification/radial: seconds; regression/linear: quality; regression/interaction: quality; regression/radial: quality; missing osx_arm64 and windows_amd64 execution evidence.
- tabdpt-v1-3-q8: classification/linear: seconds; classification/interaction: quality; classification/interaction: seconds; classification/radial: seconds; regression/linear: quality; regression/interaction: quality; regression/interaction: seconds; regression/radial: quality; regression/radial: seconds; missing osx_arm64 and windows_amd64 execution evidence.
- orion-bix-q8: classification/interaction: quality; classification/interaction: seconds; missing osx_arm64 and windows_amd64 execution evidence.
- mitra-q8: classification/linear: seconds; classification/interaction: seconds; classification/radial: quality; classification/radial: seconds; regression/linear: quality; regression/linear: seconds; regression/interaction: quality; regression/interaction: seconds; regression/radial: quality; regression/radial: seconds; missing osx_arm64 and windows_amd64 execution evidence.
- kumo-tabular-large-q8: classification/linear: seconds; classification/interaction: seconds; classification/radial: seconds; regression/linear: quality; regression/linear: seconds; regression/interaction: quality; regression/interaction: seconds; regression/radial: quality; regression/radial: seconds; missing osx_arm64 and windows_amd64 execution evidence.

## Complete staged payload sizes

These totals also include both task graphs/maps, model manifest, cards and license/notice documents. No deduplication across files is assumed.

- tabdpt-q8: 137,242,122 bytes.
- tabdpt-v1-3-q8: 135,670,329 bytes.
- orion-bix-q8: 58,802,973 bytes.
- mitra-q8: 163,064,228 bytes.
- kumo-tabular-large-q8: 929,112,107 bytes.

## Upload inventory

**No files approved for upload.** Staged candidate artifacts are retained for audit only.
The staging manifest keeps `PENDING_Q8_UPLOAD`; the published fp32 mirror pin is unchanged.
