# Task classifier seed set

The file `datasets/tasks/seed.jsonl` holds 88 short prompts, eight for each task of design section 7.3 except 'other', which were written by hand for this project and are not taken from any dataset, so they carry no outside license. They are enough to train a first task model that backs up the rules in `src/switchyard/routing/tasks.py`, and larger public sets are mapped onto the same tasks from M7 on.
