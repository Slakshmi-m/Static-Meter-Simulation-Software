# Recorded appliances for waveform W5 (PANDA, TU Dresden)

Source: PANDA, the equiPment hArmoNic DAtabase, https://panda.et.tu-dresden.de (web platform for
exchanging harmonic emission measurements of single-phase household equipment). Format
`TUDHDB_TXT_v01`: measured voltage and current samples plus harmonic tables.

| File | PANDA test point | Device (Unique_ID) | Sampling rate |
|---|---|---|---|
| TP3072_CFL_15W.txt | 3072 | CFL 15 W, COOP, CH, 2010 (CCH-001) | 1.5 MS/s |
| TP3453_LED_7W.txt | 3453 | LED 7 W dimmable, Philips, GB, 2011 (LGB-003) | 1.5 MS/s |
| TP4195_Desktop_PC_supply.txt | 4195 | Desktop supply, LC-Power, DE, 2009, DC load 150 W (NDE-046) | 1.5 MS/s |
| TP3824_Smartphone_charger.txt | 3824 | Smartphone charger (discharged battery), DE, 2009 (NDE-006) | 1.5 MS/s |
| TP5877_EV_charging_16A.txt | 5877 | Citroen C-Zero charging at 16 A, DE, 2013 (DD-GB8882) | 1.0 MS/s |

Each file holds 2 mains cycles (40 ms). Files are found by the `Unique_ID` inside, not by name.

Terms (PANDA FAQ v3.0, 27/03/2018, https://panda.et.tu-dresden.de, panda@mailbox.tu-dresden.de):
- Research use without restriction, but every document derived from PANDA must clearly name the
  PANDA database as its reference, and a copy of the final paper must be sent to
  panda@mailbox.tu-dresden.de. Any commercial use, including selling, is forbidden.
- Full access is for participating laboratories; guest login (we used it) gives only a few examples.
  Not yet confirmed with PANDA whether guest examples may be used in a student project.
- Redistribution of the files is not addressed: do not commit them to a public repository.
- Still open: meaning of the `Supply_Source` codes (all five files: 2).
