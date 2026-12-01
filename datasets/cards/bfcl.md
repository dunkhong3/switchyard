# Dataset card for bfcl

The `bfcl` suite reads `BFCL_v3_simple.json` and its answers from `gorilla-llm/Berkeley-Function-Calling-Leaderboard` (https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) at revision 61fc0608cfd831fcfbbaa676ebdfef0ed963eeda, whose dataset card gives the Apache 2.0 license. Its parameter types, such as 'dict' and 'float', are turned into JSON Schema, dots in function names become underscores, and a call is scored by its name and by arguments drawn from the values the answers allow.
