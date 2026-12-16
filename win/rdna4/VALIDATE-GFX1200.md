# Checking Brilliance on an RX 9060 (gfx1200) card

This check now covers the RX 9070 series as well as the RX 9060 series. Its guide is
[VALIDATE-RDNA4.md](VALIDATE-RDNA4.md), in the same folder (`docs\VALIDATE-RDNA4.md` in the package).

- The kit is `tools\validate-rdna4.ps1`. `tools\validate-gfx1200.ps1`, its 0.4.5 name, runs it with the
  same arguments, so a command copied from the 0.4.5 guide still works:

  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File tools\validate-gfx1200.ps1 -Model "C:\path\to\minicpm5-2b-iq8r.rad"
  ```

- An RX 9060 report still goes to the "gfx1200 validation" issue form; the kit prints its link.
- The safety rules for a coding agent are in VALIDATE-RDNA4.md, "For a coding agent: the rules". Follow
  them: named self-test cases only, one GPU process per card, no forced stops, no downloads without
  asking, and nothing posted for the user.
