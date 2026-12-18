# `tuning/` — Community Hardware Tuning Data

Machine-generated tuning results that let people with the **same hardware** reuse each other's best Cobalt Server flags.
The full protocol is in [../CONTRIBUTE.md](../CONTRIBUTE.md).

| Path | Contents |
|---|---|
| `profiles/<hardware_slug>/<engine>/<model>.json` | `cobalt-tuning-profile/v1` files written by `cobalt-server ctl profile` |
| `sweeps/<hardware_slug>/<engine>/<model>-<YYYYMMDD>.jsonl` | Raw `cobalt-server ctl sweep --out` logs (including failed variants) |
| `variants/*.txt` | Reusable sweep variant lists (one variant per line, `#` comments, `@key=value` Cobalt settings) |

Find your slug with `cobalt-server ctl hw` (`hardware_slug`), then apply a matching profile:

```bash
cobalt-server ctl apply-profile tuning/profiles/<hardware_slug>/<engine>/<model>.json --wait
cobalt-server ctl bench
```
