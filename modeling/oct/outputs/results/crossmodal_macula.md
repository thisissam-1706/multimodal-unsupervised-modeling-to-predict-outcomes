# Cross-modal alignment (macula, OCT variant `projected`, n = 13)

Exploratory; leave-one-person-out; permutation p-values with 10000 permutations. 'chance' = mean of the null.
Variant was selected on these same people (see oct_quality). E6 is OCT-only, so the glycemic ablation does not apply to it.

| eval                    | patient   | glycemic   |   k | method   |   n | metric       |   value |   chance |      p |
|:------------------------|:----------|:-----------|----:|:---------|----:|:-------------|--------:|---------:|-------:|
| E4_RSA                  | z         | True       |     |          |  13 | spearman_rho | -0.1124 |   0.0004 | 0.8258 |
| E5_crossmodal_retrieval | z         | True       |   2 | ridge    |  13 | top1         |  0.0769 |   0.0813 | 0.7386 |
| E5_crossmodal_retrieval | z         | True       |   2 | ridge    |  13 | top3         |  0.0769 |   0.2379 | 0.9951 |
| E5_crossmodal_retrieval | z         | True       |   2 | ridge    |  13 | mrr          |  0.2318 |   0.256  | 0.6532 |
| E5_crossmodal_retrieval | z         | True       |   2 | cca      |  13 | top1         |  0      |   0.0651 | 1      |
| E5_crossmodal_retrieval | z         | True       |   2 | cca      |  13 | top3         |  0      |   0.2125 | 1      |
| E5_crossmodal_retrieval | z         | True       |   2 | cca      |  13 | mrr          |  0.1445 |   0.2332 | 0.9331 |
| E5_crossmodal_retrieval | z         | True       |   3 | ridge    |  13 | top1         |  0      |   0.0862 | 1      |
| E5_crossmodal_retrieval | z         | True       |   3 | ridge    |  13 | top3         |  0.0769 |   0.2452 | 0.9827 |
| E5_crossmodal_retrieval | z         | True       |   3 | ridge    |  13 | mrr          |  0.1676 |   0.2592 | 0.9395 |
| E5_crossmodal_retrieval | z         | True       |   3 | cca      |  13 | top1         |  0      |   0.0612 | 1      |
| E5_crossmodal_retrieval | z         | True       |   3 | cca      |  13 | top3         |  0.0769 |   0.2143 | 0.9321 |
| E5_crossmodal_retrieval | z         | True       |   3 | cca      |  13 | mrr          |  0.1645 |   0.2311 | 0.8332 |
| E5_crossmodal_retrieval | z         | True       |   5 | ridge    |  13 | top1         |  0.0769 |   0.0805 | 0.6743 |
| E5_crossmodal_retrieval | z         | True       |   5 | ridge    |  13 | top3         |  0.2308 |   0.2572 | 0.7068 |
| E5_crossmodal_retrieval | z         | True       |   5 | ridge    |  13 | mrr          |  0.2265 |   0.2533 | 0.6286 |
| E5_crossmodal_retrieval | z         | True       |   5 | cca      |  13 | top1         |  0.0769 |   0.0585 | 0.5255 |
| E5_crossmodal_retrieval | z         | True       |   5 | cca      |  13 | top3         |  0.1538 |   0.2081 | 0.7532 |
| E5_crossmodal_retrieval | z         | True       |   5 | cca      |  13 | mrr          |  0.2285 |   0.2289 | 0.4486 |
| E4_RSA                  | z         | False      |     |          |  13 | spearman_rho | -0.0354 |   0.0001 | 0.6137 |
| E5_crossmodal_retrieval | z         | False      |   2 | ridge    |  13 | top1         |  0      |   0.0984 | 1      |
| E5_crossmodal_retrieval | z         | False      |   2 | ridge    |  13 | top3         |  0.1538 |   0.2571 | 0.957  |
| E5_crossmodal_retrieval | z         | False      |   2 | ridge    |  13 | mrr          |  0.1979 |   0.2653 | 0.8897 |
| E5_crossmodal_retrieval | z         | False      |   2 | cca      |  13 | top1         |  0      |   0.0672 | 1      |
| E5_crossmodal_retrieval | z         | False      |   2 | cca      |  13 | top3         |  0.0769 |   0.2047 | 0.9331 |
| E5_crossmodal_retrieval | z         | False      |   2 | cca      |  13 | mrr          |  0.1695 |   0.2316 | 0.8272 |
| E5_crossmodal_retrieval | z         | False      |   3 | ridge    |  13 | top1         |  0.0769 |   0.2062 | 0.9725 |
| E5_crossmodal_retrieval | z         | False      |   3 | ridge    |  13 | top3         |  0.4615 |   0.4106 | 0.4339 |
| E5_crossmodal_retrieval | z         | False      |   3 | ridge    |  13 | mrr          |  0.3513 |   0.3825 | 0.6501 |
| E5_crossmodal_retrieval | z         | False      |   3 | cca      |  13 | top1         |  0.0769 |   0.07   | 0.5984 |
| E5_crossmodal_retrieval | z         | False      |   3 | cca      |  13 | top3         |  0.1538 |   0.212  | 0.7582 |
| E5_crossmodal_retrieval | z         | False      |   3 | cca      |  13 | mrr          |  0.2232 |   0.2363 | 0.5245 |
| E5_crossmodal_retrieval | z         | False      |   5 | ridge    |  13 | top1         |  0      |   0.0505 | 1      |
| E5_crossmodal_retrieval | z         | False      |   5 | ridge    |  13 | top3         |  0.1538 |   0.1673 | 0.715  |
| E5_crossmodal_retrieval | z         | False      |   5 | ridge    |  13 | mrr          |  0.1758 |   0.1982 | 0.6334 |
| E5_crossmodal_retrieval | z         | False      |   5 | cca      |  13 | top1         |  0.1538 |   0.0561 | 0.1598 |
| E5_crossmodal_retrieval | z         | False      |   5 | cca      |  13 | top3         |  0.3846 |   0.2072 | 0.1558 |
| E5_crossmodal_retrieval | z         | False      |   5 | cca      |  13 | mrr          |  0.3345 |   0.2274 | 0.0859 |
| E4_RSA                  | raw       | True       |     |          |  13 | spearman_rho | -0.0943 |   0.0002 | 0.7996 |
| E5_crossmodal_retrieval | raw       | True       |   2 | ridge    |  13 | top1         |  0.0769 |   0.1148 | 0.8222 |
| E5_crossmodal_retrieval | raw       | True       |   2 | ridge    |  13 | top3         |  0.2308 |   0.3536 | 0.9099 |
| E5_crossmodal_retrieval | raw       | True       |   2 | ridge    |  13 | mrr          |  0.2638 |   0.3197 | 0.7813 |
| E5_crossmodal_retrieval | raw       | True       |   2 | cca      |  13 | top1         |  0.1538 |   0.0506 | 0.1369 |
| E5_crossmodal_retrieval | raw       | True       |   2 | cca      |  13 | top3         |  0.2308 |   0.2013 | 0.4955 |
| E5_crossmodal_retrieval | raw       | True       |   2 | cca      |  13 | mrr          |  0.2714 |   0.2264 | 0.2188 |
| E5_crossmodal_retrieval | raw       | True       |   3 | ridge    |  13 | top1         |  0.1538 |   0.1399 | 0.575  |
| E5_crossmodal_retrieval | raw       | True       |   3 | ridge    |  13 | top3         |  0.3846 |   0.3876 | 0.6343 |
| E5_crossmodal_retrieval | raw       | True       |   3 | ridge    |  13 | mrr          |  0.3462 |   0.3381 | 0.4285 |
| E5_crossmodal_retrieval | raw       | True       |   3 | cca      |  13 | top1         |  0.0769 |   0.0529 | 0.4915 |
| E5_crossmodal_retrieval | raw       | True       |   3 | cca      |  13 | top3         |  0.2308 |   0.2015 | 0.4925 |
| E5_crossmodal_retrieval | raw       | True       |   3 | cca      |  13 | mrr          |  0.2342 |   0.2254 | 0.4086 |
| E5_crossmodal_retrieval | raw       | True       |   5 | ridge    |  13 | top1         |  0.0769 |   0.1549 | 0.897  |
| E5_crossmodal_retrieval | raw       | True       |   5 | ridge    |  13 | top3         |  0.2308 |   0.4614 | 0.9842 |
| E5_crossmodal_retrieval | raw       | True       |   5 | ridge    |  13 | mrr          |  0.2796 |   0.375  | 0.9062 |
| E5_crossmodal_retrieval | raw       | True       |   5 | cca      |  13 | top1         |  0.1538 |   0.0477 | 0.1349 |
| E5_crossmodal_retrieval | raw       | True       |   5 | cca      |  13 | top3         |  0.2308 |   0.1994 | 0.4905 |
| E5_crossmodal_retrieval | raw       | True       |   5 | cca      |  13 | mrr          |  0.286  |   0.2212 | 0.1568 |
| E4_RSA                  | raw       | False      |     |          |  13 | spearman_rho | -0.115  |  -0.0021 | 0.8408 |
| E5_crossmodal_retrieval | raw       | False      |   2 | ridge    |  13 | top1         |  0.1538 |   0.1211 | 0.49   |
| E5_crossmodal_retrieval | raw       | False      |   2 | ridge    |  13 | top3         |  0.2308 |   0.3599 | 0.923  |
| E5_crossmodal_retrieval | raw       | False      |   2 | ridge    |  13 | mrr          |  0.3194 |   0.3244 | 0.5034 |
| E5_crossmodal_retrieval | raw       | False      |   2 | cca      |  13 | top1         |  0.0769 |   0.0628 | 0.5674 |
| E5_crossmodal_retrieval | raw       | False      |   2 | cca      |  13 | top3         |  0.1538 |   0.213  | 0.7992 |
| E5_crossmodal_retrieval | raw       | False      |   2 | cca      |  13 | mrr          |  0.2267 |   0.2361 | 0.5085 |
| E5_crossmodal_retrieval | raw       | False      |   3 | ridge    |  13 | top1         |  0.1538 |   0.1357 | 0.5558 |
| E5_crossmodal_retrieval | raw       | False      |   3 | ridge    |  13 | top3         |  0.2308 |   0.3687 | 0.9403 |
| E5_crossmodal_retrieval | raw       | False      |   3 | ridge    |  13 | mrr          |  0.3175 |   0.3309 | 0.5502 |
| E5_crossmodal_retrieval | raw       | False      |   3 | cca      |  13 | top1         |  0.0769 |   0.0544 | 0.5015 |
| E5_crossmodal_retrieval | raw       | False      |   3 | cca      |  13 | top3         |  0.1538 |   0.1941 | 0.7642 |
| E5_crossmodal_retrieval | raw       | False      |   3 | cca      |  13 | mrr          |  0.2284 |   0.2251 | 0.4286 |
| E5_crossmodal_retrieval | raw       | False      |   5 | ridge    |  13 | top1         |  0.0769 |   0.1712 | 0.9181 |
| E5_crossmodal_retrieval | raw       | False      |   5 | ridge    |  13 | top3         |  0.2308 |   0.4721 | 0.9841 |
| E5_crossmodal_retrieval | raw       | False      |   5 | ridge    |  13 | mrr          |  0.297  |   0.3865 | 0.8684 |
| E5_crossmodal_retrieval | raw       | False      |   5 | cca      |  13 | top1         |  0      |   0.0512 | 1      |
| E5_crossmodal_retrieval | raw       | False      |   5 | cca      |  13 | top3         |  0.0769 |   0.2064 | 0.9391 |
| E5_crossmodal_retrieval | raw       | False      |   5 | cca      |  13 | mrr          |  0.1783 |   0.2246 | 0.7273 |
| E6_oct_to_variable      | age       |            |   2 | ridge    |  13 | spearman_rho |  0.011  |  -0.2527 | 0.21   |
| E6_oct_to_variable      | age       |            |   3 | ridge    |  13 | spearman_rho |  0.2818 |  -0.1998 | 0.0917 |
| E6_oct_to_variable      | age       |            |   5 | ridge    |  13 | spearman_rho |  0.2569 |  -0.1489 | 0.1547 |
| E6_oct_to_variable      | bmi       |            |   2 | ridge    |  12 | spearman_rho |  0.1958 |  -0.3043 | 0.0802 |
| E6_oct_to_variable      | bmi       |            |   3 | ridge    |  12 | spearman_rho |  0.1748 |  -0.2369 | 0.1483 |
| E6_oct_to_variable      | bmi       |            |   5 | ridge    |  12 | spearman_rho |  0.3497 |  -0.1786 | 0.1049 |
| E6_oct_to_variable      | hba1c     |            |   2 | ridge    |  13 | spearman_rho | -0.6205 |  -0.2152 | 0.9201 |
| E6_oct_to_variable      | hba1c     |            |   3 | ridge    |  13 | spearman_rho | -0.4321 |  -0.1718 | 0.7801 |
| E6_oct_to_variable      | hba1c     |            |   5 | ridge    |  13 | spearman_rho | -0.0609 |  -0.1343 | 0.4051 |
| E6_oct_to_variable      | sys_bp_1  |            |   2 | ridge    |  13 | spearman_rho | -0.0769 |  -0.254  | 0.2971 |
| E6_oct_to_variable      | sys_bp_1  |            |   3 | ridge    |  13 | spearman_rho | -0.2967 |  -0.2    | 0.5842 |
| E6_oct_to_variable      | sys_bp_1  |            |   5 | ridge    |  13 | spearman_rho | -0.4176 |  -0.1597 | 0.7328 |
| E6_oct_to_variable      | hdl       |            |   2 | ridge    |  13 | spearman_rho | -0.379  |  -0.2494 | 0.634  |
| E6_oct_to_variable      | hdl       |            |   3 | ridge    |  13 | spearman_rho | -0.426  |  -0.1952 | 0.7246 |
| E6_oct_to_variable      | hdl       |            |   5 | ridge    |  13 | spearman_rho | -0.2628 |  -0.1517 | 0.5925 |