# Dataset card for math500

The `math500` suite reads `HuggingFaceH4/MATH-500` (https://huggingface.co/datasets/HuggingFaceH4/MATH-500) at revision 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be. Its dataset card states no license, so it is used only on this machine and never redistributed, which is the same rule design section 14.1 sets for RouterBench. Answers are compared after simplification with sympy, and only text made of digits, operators and a few known names ever reaches sympy's parser.
