# Accepted reference and recovery

`validation-replay-001` names the frozen December 3 validation reconstruction. The local Git tag of that name preserves the original replay source, documentation and checksum lock. The accepted CSV hash had already been recorded in the experiment log. During sealing we checked that hash and compared the replay source bytes with the hash stored by the original run.

The three private run outputs are read-only. A second read-only copy in `runs/sealed/<archive_sha256>.zip` contains those outputs, the exact replay script bytes and the recovery inventory. The archive filename and each member's digest are pinned in [the experiment lock](../experiments/validation-replay-001.lock.json). The code and lock are versioned. The data-bearing files stay in ignored private storage.

Run `python scripts/verify_reference.py` before analyzing the local files. Use a new output directory for each rerun. To recover a damaged copy, extract the verified archive into a **new** private location and check the member digests against the tagged lock. Preserve the damaged material for diagnosis. The local read-only flags guard against accidental edits, and the hashes detect changes. Both copies reside on the same machine.
