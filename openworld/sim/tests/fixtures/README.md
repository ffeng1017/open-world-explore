Verbatim copies of files at commit a7054d6 (the RoboCasa pipeline before the
DexJoCo changes). `test_sim_data.py` loads them to check that RoboCasa
behaviour is bit-identical: the random explorer's actions and RNG draws, the
writer's annotation / sample-list / dataset_info output, and the collector's
resolved configs. Do not edit them; they are not imported by the package.
