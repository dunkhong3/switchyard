# Dataset card for routerbench

The `routerbench` suite would read `withmartian/routerbench` (https://huggingface.co/datasets/withmartian/routerbench), whose dataset card states no license, so design section 14.1 allows only local use. The dataset is published only as Python pickle files, and loading a pickle can run any code its author put in it, so the loader skips the suite with that reason instead of loading untrusted files.
