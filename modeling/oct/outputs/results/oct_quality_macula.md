# OCT representation quality (macula, n = 13 people)

Exploratory. All fits leave-one-person-out. Chance and permutation p-values (n_perm = 10000) shown.

## Pooled results (mean over device pairs / eyes)

| eval                   |   ('top1', 'centred') |   ('top1', 'projected') |   ('top1', 'raw') |   ('mrr', 'centred') |   ('mrr', 'projected') |   ('mrr', 'raw') |   ('p_mrr', 'centred') |   ('p_mrr', 'projected') |   ('p_mrr', 'raw') |   ('chance_mrr', 'centred') |   ('chance_mrr', 'projected') |   ('chance_mrr', 'raw') |
|:-----------------------|----------------------:|------------------------:|------------------:|---------------------:|-----------------------:|-----------------:|-----------------------:|-------------------------:|-------------------:|----------------------------:|------------------------------:|------------------------:|
| E1_cross_device_POOLED |                0.3721 |                  0.804  |            0.1432 |               0.5456 |                 0.8984 |           0.3085 |                 0.0001 |                   0.0001 |             0.0001 |                      0.2516 |                        0.2513 |                  0.2516 |
| E2_other_eye_POOLED    |                0.4527 |                  0.8221 |            0.4615 |               0.6163 |                 0.896  |           0.5994 |                 0.0001 |                   0.0001 |             0.0001 |                      0.2483 |                        0.2484 |                  0.2481 |

## E3 device leakage (balanced accuracy of predicting device; lower after harmonisation is better)

| variant   |   top1 |   chance_top1 |
|:----------|-------:|--------------:|
| raw       | 0.9599 |          0.25 |
| centred   | 0.4079 |          0.25 |
| projected | 0.27   |          0.25 |

**Best variant by mean E1 MRR: `projected`.** This choice was made on these 13 people (the same people used for all later evaluations), so later results are optimistic by selection.

## All rows

| variant   | eval                   | query_dev             | cand_dev              | eye   |   n |   top1 |   chance_top1 |   p_top1 |     top3 |   chance_top3 |   p_top3 |      mrr |   chance_mrr |    p_mrr |
|:----------|:-----------------------|:----------------------|:----------------------|:------|----:|-------:|--------------:|---------:|---------:|--------------:|---------:|---------:|-------------:|---------:|
| raw       | E1_cross_device        | heidelberg_spectralis | topcon_maestro2       | l     |  12 | 0.0833 |        0.0833 |   1      |   0.25   |        0.2503 |   0.9171 |   0.2582 |       0.2587 |   0.6008 |
| raw       | E1_cross_device        | heidelberg_spectralis | topcon_maestro2       | r     |  12 | 0.0833 |        0.0827 |   0.7877 |   0.3333 |        0.2501 |   0.2779 |   0.2941 |       0.2583 |   0.2136 |
| raw       | E1_cross_device        | heidelberg_spectralis | topcon_triton         | l     |  12 | 0.3333 |        0.084  |   0.0047 |   0.5    |        0.2502 |   0.026  |   0.4843 |       0.2588 |   0.0002 |
| raw       | E1_cross_device        | heidelberg_spectralis | topcon_triton         | r     |  12 | 0.0833 |        0.0822 |   0.7873 |   0.5    |        0.2471 |   0.0346 |   0.3367 |       0.257  |   0.088  |
| raw       | E1_cross_device        | heidelberg_spectralis | zeiss_cirrus          | l     |  12 | 0.0833 |        0.0833 |   1      |   0.25   |        0.25   |   1      |   0.276  |       0.2586 |   0.0259 |
| raw       | E1_cross_device        | heidelberg_spectralis | zeiss_cirrus          | r     |  12 | 0.1667 |        0.0835 |   0.1922 |   0.25   |        0.2495 |   0.913  |   0.304  |       0.2586 |   0.1097 |
| raw       | E1_cross_device        | topcon_maestro2       | heidelberg_spectralis | l     |  12 | 0.0833 |        0.0833 |   1      |   0.3333 |        0.2497 |   0.262  |   0.2682 |       0.2586 |   0.0162 |
| raw       | E1_cross_device        | topcon_maestro2       | heidelberg_spectralis | r     |  12 | 0.0833 |        0.0833 |   1      |   0.25   |        0.25   |   1      |   0.2586 |       0.2586 |   0.7491 |
| raw       | E1_cross_device        | topcon_maestro2       | topcon_triton         | l     |  13 | 0.0769 |        0.0769 |   1      |   0.3077 |        0.2311 |   0.145  |   0.2672 |       0.2447 |   0.0192 |
| raw       | E1_cross_device        | topcon_maestro2       | topcon_triton         | r     |  13 | 0.0769 |        0.077  |   0.9226 |   0.2308 |        0.2306 |   0.804  |   0.2512 |       0.2447 |   0.2103 |
| raw       | E1_cross_device        | topcon_maestro2       | zeiss_cirrus          | l     |  13 | 0.0769 |        0.0773 |   0.9267 |   0.3077 |        0.2306 |   0.275  |   0.2822 |       0.2448 |   0.0862 |
| raw       | E1_cross_device        | topcon_maestro2       | zeiss_cirrus          | r     |  13 | 0.3077 |        0.077  |   0.0051 |   0.3846 |        0.2316 |   0.0998 |   0.4166 |       0.2447 |   0.0012 |
| raw       | E1_cross_device        | topcon_triton         | heidelberg_spectralis | l     |  12 | 0.25   |        0.0826 |   0.0536 |   0.3333 |        0.2495 |   0.3116 |   0.382  |       0.2581 |   0.0235 |
| raw       | E1_cross_device        | topcon_triton         | heidelberg_spectralis | r     |  12 | 0.1667 |        0.0843 |   0.2296 |   0.3333 |        0.2514 |   0.347  |   0.3361 |       0.2596 |   0.0828 |
| raw       | E1_cross_device        | topcon_triton         | topcon_maestro2       | l     |  13 | 0.1538 |        0.0769 |   0.1323 |   0.3077 |        0.2313 |   0.1943 |   0.2919 |       0.2446 |   0.0693 |
| raw       | E1_cross_device        | topcon_triton         | topcon_maestro2       | r     |  13 | 0.1538 |        0.077  |   0.1407 |   0.3077 |        0.2303 |   0.3056 |   0.3048 |       0.2445 |   0.0168 |
| raw       | E1_cross_device        | topcon_triton         | zeiss_cirrus          | l     |  13 | 0.0769 |        0.0769 |   1      |   0.2308 |        0.2308 |   1      |   0.265  |       0.2447 |   0.0006 |
| raw       | E1_cross_device        | topcon_triton         | zeiss_cirrus          | r     |  13 | 0.2308 |        0.0775 |   0.0444 |   0.2308 |        0.2306 |   0.9228 |   0.3376 |       0.2449 |   0.008  |
| raw       | E1_cross_device        | zeiss_cirrus          | heidelberg_spectralis | l     |  12 | 0.1667 |        0.083  |   0.2636 |   0.25   |        0.25   |   1      |   0.3009 |       0.2585 |   0.0245 |
| raw       | E1_cross_device        | zeiss_cirrus          | heidelberg_spectralis | r     |  12 | 0.0833 |        0.0833 |   1      |   0.25   |        0.25   |   1      |   0.2586 |       0.2586 |   1      |
| raw       | E1_cross_device        | zeiss_cirrus          | topcon_maestro2       | l     |  13 | 0.0769 |        0.0771 |   0.7085 |   0.3077 |        0.2316 |   0.3086 |   0.2716 |       0.2448 |   0.2732 |
| raw       | E1_cross_device        | zeiss_cirrus          | topcon_maestro2       | r     |  13 | 0.2308 |        0.0764 |   0.0577 |   0.3077 |        0.2296 |   0.2674 |   0.373  |       0.2441 |   0.0077 |
| raw       | E1_cross_device        | zeiss_cirrus          | topcon_triton         | l     |  13 | 0.0769 |        0.0769 |   1      |   0.2308 |        0.2308 |   1      |   0.2471 |       0.2446 |   0.1929 |
| raw       | E1_cross_device        | zeiss_cirrus          | topcon_triton         | r     |  13 | 0.2308 |        0.0772 |   0.0281 |   0.2308 |        0.2308 |   1      |   0.3373 |       0.2447 |   0.0031 |
| raw       | E2_other_eye           | heidelberg_spectralis | heidelberg_spectralis | l->r  |  12 | 0.5833 |        0.0846 |   0.0001 |   0.6667 |        0.251  |   0.004  |   0.6676 |       0.2599 |   0.0001 |
| raw       | E2_other_eye           | heidelberg_spectralis | heidelberg_spectralis | r->l  |  12 | 0.4167 |        0.0828 |   0.0015 |   0.75   |        0.2504 |   0.0005 |   0.6023 |       0.2587 |   0.0001 |
| raw       | E2_other_eye           | topcon_maestro2       | topcon_maestro2       | l->r  |  13 | 0.4615 |        0.0765 |   0.0004 |   0.6923 |        0.2296 |   0.0004 |   0.5874 |       0.2443 |   0.0001 |
| raw       | E2_other_eye           | topcon_maestro2       | topcon_maestro2       | r->l  |  13 | 0.3846 |        0.0762 |   0.0005 |   0.5385 |        0.2305 |   0.0086 |   0.5073 |       0.2441 |   0.0004 |
| raw       | E2_other_eye           | topcon_triton         | topcon_triton         | l->r  |  13 | 0.3846 |        0.0771 |   0.0016 |   0.4615 |        0.2308 |   0.04   |   0.5072 |       0.2448 |   0.0008 |
| raw       | E2_other_eye           | topcon_triton         | topcon_triton         | r->l  |  13 | 0.4615 |        0.0757 |   0.0005 |   0.6923 |        0.229  |   0.0005 |   0.6182 |       0.2436 |   0.0001 |
| raw       | E2_other_eye           | zeiss_cirrus          | zeiss_cirrus          | l->r  |  13 | 0.4615 |        0.0762 |   0.0004 |   0.6923 |        0.2298 |   0.0007 |   0.625  |       0.2441 |   0.0001 |
| raw       | E2_other_eye           | zeiss_cirrus          | zeiss_cirrus          | r->l  |  13 | 0.5385 |        0.0778 |   0.0001 |   0.7692 |        0.2318 |   0.0001 |   0.6802 |       0.2456 |   0.0001 |
| raw       | E1_cross_device_POOLED | all                   | all                   | all   | 300 | 0.1432 |        0.0801 |   0.0001 |   0.3007 |        0.2403 |   0.0001 |   0.3085 |       0.2516 |   0.0001 |
| raw       | E2_other_eye_POOLED    | all                   | all                   | all   | 102 | 0.4615 |        0.0784 |   0.0001 |   0.6579 |        0.2354 |   0.0001 |   0.5994 |       0.2481 |   0.0001 |
| raw       | E3_device_leakage      | all                   | all                   | all   | 102 | 0.9599 |        0.25   | nan      | nan      |      nan      | nan      | nan      |     nan      | nan      |
| centred   | E1_cross_device        | heidelberg_spectralis | topcon_maestro2       | l     |  12 | 0.5    |        0.0833 |   0.0001 |   0.5833 |        0.252  |   0.0129 |   0.6231 |       0.2596 |   0.0001 |
| centred   | E1_cross_device        | heidelberg_spectralis | topcon_maestro2       | r     |  12 | 0.3333 |        0.0834 |   0.0121 |   0.6667 |        0.25   |   0.0021 |   0.534  |       0.2585 |   0.0009 |
| centred   | E1_cross_device        | heidelberg_spectralis | topcon_triton         | l     |  12 | 0.0833 |        0.0852 |   0.6654 |   0.1667 |        0.2521 |   0.8516 |   0.232  |       0.2605 |   0.6212 |
| centred   | E1_cross_device        | heidelberg_spectralis | topcon_triton         | r     |  12 | 0.0833 |        0.0834 |   0.6587 |   0.4167 |        0.249  |   0.1577 |   0.3639 |       0.2584 |   0.0865 |
| centred   | E1_cross_device        | heidelberg_spectralis | zeiss_cirrus          | l     |  12 | 0.3333 |        0.0823 |   0.0071 |   0.5833 |        0.2476 |   0.0097 |   0.5002 |       0.2574 |   0.0015 |
| centred   | E1_cross_device        | heidelberg_spectralis | zeiss_cirrus          | r     |  12 | 0.4167 |        0.0827 |   0.0013 |   0.75   |        0.2481 |   0.0003 |   0.6045 |       0.2579 |   0.0001 |
| centred   | E1_cross_device        | topcon_maestro2       | heidelberg_spectralis | l     |  12 | 0.4167 |        0.0826 |   0.0016 |   0.75   |        0.2494 |   0.0004 |   0.6195 |       0.2583 |   0.0001 |
| centred   | E1_cross_device        | topcon_maestro2       | heidelberg_spectralis | r     |  12 | 0.6667 |        0.085  |   0.0001 |   0.6667 |        0.2504 |   0.0014 |   0.7206 |       0.2597 |   0.0001 |
| centred   | E1_cross_device        | topcon_maestro2       | topcon_triton         | l     |  13 | 0.2308 |        0.0774 |   0.0742 |   0.3846 |        0.2304 |   0.155  |   0.4124 |       0.2448 |   0.017  |
| centred   | E1_cross_device        | topcon_maestro2       | topcon_triton         | r     |  13 | 0.4615 |        0.0761 |   0.0004 |   0.7692 |        0.2313 |   0.0001 |   0.6457 |       0.2442 |   0.0001 |
| centred   | E1_cross_device        | topcon_maestro2       | zeiss_cirrus          | l     |  13 | 0.6154 |        0.0771 |   0.0001 |   0.8462 |        0.2321 |   0.0001 |   0.741  |       0.2451 |   0.0001 |
| centred   | E1_cross_device        | topcon_maestro2       | zeiss_cirrus          | r     |  13 | 0.4615 |        0.078  |   0.0002 |   0.6154 |        0.2315 |   0.002  |   0.6016 |       0.2457 |   0.0001 |
| centred   | E1_cross_device        | topcon_triton         | heidelberg_spectralis | l     |  12 | 0.1667 |        0.0836 |   0.2639 |   0.3333 |        0.2507 |   0.3487 |   0.3518 |       0.2589 |   0.1063 |
| centred   | E1_cross_device        | topcon_triton         | heidelberg_spectralis | r     |  12 | 0.3333 |        0.0834 |   0.0172 |   0.5    |        0.2486 |   0.0562 |   0.5001 |       0.2583 |   0.0046 |
| centred   | E1_cross_device        | topcon_triton         | topcon_maestro2       | l     |  13 | 0.2308 |        0.0775 |   0.07   |   0.6154 |        0.2322 |   0.0028 |   0.458  |       0.2451 |   0.0047 |
| centred   | E1_cross_device        | topcon_triton         | topcon_maestro2       | r     |  13 | 0.5385 |        0.0774 |   0.0001 |   0.6923 |        0.2314 |   0.0006 |   0.6628 |       0.2448 |   0.0001 |
| centred   | E1_cross_device        | topcon_triton         | zeiss_cirrus          | l     |  13 | 0.2308 |        0.0758 |   0.0676 |   0.6923 |        0.23   |   0.0008 |   0.4654 |       0.244  |   0.003  |
| centred   | E1_cross_device        | topcon_triton         | zeiss_cirrus          | r     |  13 | 0.4615 |        0.0772 |   0.0008 |   0.6923 |        0.2304 |   0.0006 |   0.618  |       0.2447 |   0.0001 |
| centred   | E1_cross_device        | zeiss_cirrus          | heidelberg_spectralis | l     |  12 | 0.3333 |        0.0828 |   0.0109 |   0.6667 |        0.2507 |   0.0013 |   0.5266 |       0.2582 |   0.0011 |
| centred   | E1_cross_device        | zeiss_cirrus          | heidelberg_spectralis | r     |  12 | 0.4167 |        0.0816 |   0.0013 |   0.75   |        0.2505 |   0.0004 |   0.6188 |       0.2577 |   0.0002 |
| centred   | E1_cross_device        | zeiss_cirrus          | topcon_maestro2       | l     |  13 | 0.6154 |        0.0766 |   0.0001 |   0.7692 |        0.2303 |   0.0001 |   0.7308 |       0.2444 |   0.0001 |
| centred   | E1_cross_device        | zeiss_cirrus          | topcon_maestro2       | r     |  13 | 0.4615 |        0.0761 |   0.0005 |   0.6923 |        0.2293 |   0.0006 |   0.6174 |       0.2439 |   0.0001 |
| centred   | E1_cross_device        | zeiss_cirrus          | topcon_triton         | l     |  13 | 0.3077 |        0.0764 |   0.0141 |   0.6154 |        0.2323 |   0.0036 |   0.4907 |       0.2445 |   0.0025 |
| centred   | E1_cross_device        | zeiss_cirrus          | topcon_triton         | r     |  13 | 0.2308 |        0.0761 |   0.0636 |   0.6923 |        0.2291 |   0.0004 |   0.4559 |       0.244  |   0.0041 |
| centred   | E2_other_eye           | heidelberg_spectralis | heidelberg_spectralis | l->r  |  12 | 0.5    |        0.0841 |   0.0003 |   0.8333 |        0.2507 |   0.0001 |   0.6601 |       0.2592 |   0.0001 |
| centred   | E2_other_eye           | heidelberg_spectralis | heidelberg_spectralis | r->l  |  12 | 0.5833 |        0.0834 |   0.0001 |   0.75   |        0.2512 |   0.0006 |   0.6779 |       0.2592 |   0.0001 |
| centred   | E2_other_eye           | topcon_maestro2       | topcon_maestro2       | l->r  |  13 | 0.3846 |        0.0767 |   0.0017 |   0.6154 |        0.2306 |   0.0033 |   0.5494 |       0.2447 |   0.0002 |
| centred   | E2_other_eye           | topcon_maestro2       | topcon_maestro2       | r->l  |  13 | 0.3077 |        0.0766 |   0.0126 |   0.6154 |        0.2308 |   0.0014 |   0.4945 |       0.2447 |   0.0012 |
| centred   | E2_other_eye           | topcon_triton         | topcon_triton         | l->r  |  13 | 0.3846 |        0.0768 |   0.0014 |   0.7692 |        0.2308 |   0.0001 |   0.5777 |       0.2447 |   0.0001 |
| centred   | E2_other_eye           | topcon_triton         | topcon_triton         | r->l  |  13 | 0.4615 |        0.0756 |   0.0005 |   0.6923 |        0.229  |   0.0011 |   0.6212 |       0.2433 |   0.0001 |
| centred   | E2_other_eye           | zeiss_cirrus          | zeiss_cirrus          | l->r  |  13 | 0.4615 |        0.0769 |   0.0001 |   0.6923 |        0.2309 |   0.0005 |   0.6346 |       0.2447 |   0.0001 |
| centred   | E2_other_eye           | zeiss_cirrus          | zeiss_cirrus          | r->l  |  13 | 0.5385 |        0.0785 |   0.0001 |   0.9231 |        0.2313 |   0.0001 |   0.7147 |       0.2457 |   0.0001 |
| centred   | E1_cross_device_POOLED | all                   | all                   | all   | 300 | 0.3721 |        0.08   |   0.0001 |   0.6213 |        0.2404 |   0.0001 |   0.5456 |       0.2516 |   0.0001 |
| centred   | E2_other_eye_POOLED    | all                   | all                   | all   | 102 | 0.4527 |        0.0786 |   0.0001 |   0.7364 |        0.2356 |   0.0001 |   0.6163 |       0.2483 |   0.0001 |
| centred   | E3_device_leakage      | all                   | all                   | all   | 102 | 0.4079 |        0.25   | nan      | nan      |      nan      | nan      | nan      |     nan      | nan      |
| projected | E1_cross_device        | heidelberg_spectralis | topcon_maestro2       | l     |  12 | 1      |        0.0832 |   0.0001 |   1      |        0.2509 |   0.0001 |   1      |       0.2586 |   0.0001 |
| projected | E1_cross_device        | heidelberg_spectralis | topcon_maestro2       | r     |  12 | 0.8333 |        0.0838 |   0.0001 |   1      |        0.2512 |   0.0001 |   0.9167 |       0.2591 |   0.0001 |
| projected | E1_cross_device        | heidelberg_spectralis | topcon_triton         | l     |  12 | 0.8333 |        0.0825 |   0.0001 |   1      |        0.2488 |   0.0001 |   0.9028 |       0.2575 |   0.0001 |
| projected | E1_cross_device        | heidelberg_spectralis | topcon_triton         | r     |  12 | 0.5833 |        0.0837 |   0.0001 |   1      |        0.2495 |   0.0001 |   0.7917 |       0.2586 |   0.0001 |
| projected | E1_cross_device        | heidelberg_spectralis | zeiss_cirrus          | l     |  12 | 0.75   |        0.0832 |   0.0001 |   1      |        0.2506 |   0.0001 |   0.875  |       0.2585 |   0.0001 |
| projected | E1_cross_device        | heidelberg_spectralis | zeiss_cirrus          | r     |  12 | 0.8333 |        0.0821 |   0.0001 |   1      |        0.249  |   0.0001 |   0.9167 |       0.2574 |   0.0001 |
| projected | E1_cross_device        | topcon_maestro2       | heidelberg_spectralis | l     |  12 | 1      |        0.0833 |   0.0001 |   1      |        0.2504 |   0.0001 |   1      |       0.2587 |   0.0001 |
| projected | E1_cross_device        | topcon_maestro2       | heidelberg_spectralis | r     |  12 | 0.8333 |        0.0836 |   0.0001 |   1      |        0.2493 |   0.0001 |   0.9167 |       0.2585 |   0.0001 |
| projected | E1_cross_device        | topcon_maestro2       | topcon_triton         | l     |  13 | 0.8462 |        0.0769 |   0.0001 |   1      |        0.2301 |   0.0001 |   0.9231 |       0.2446 |   0.0001 |
| projected | E1_cross_device        | topcon_maestro2       | topcon_triton         | r     |  13 | 0.5385 |        0.0758 |   0.0001 |   1      |        0.2288 |   0.0001 |   0.7692 |       0.2433 |   0.0001 |
| projected | E1_cross_device        | topcon_maestro2       | zeiss_cirrus          | l     |  13 | 1      |        0.0767 |   0.0001 |   1      |        0.232  |   0.0001 |   1      |       0.2451 |   0.0001 |
| projected | E1_cross_device        | topcon_maestro2       | zeiss_cirrus          | r     |  13 | 0.8462 |        0.0778 |   0.0001 |   1      |        0.2316 |   0.0001 |   0.9231 |       0.2455 |   0.0001 |
| projected | E1_cross_device        | topcon_triton         | heidelberg_spectralis | l     |  12 | 1      |        0.0827 |   0.0001 |   1      |        0.2496 |   0.0001 |   1      |       0.2581 |   0.0001 |
| projected | E1_cross_device        | topcon_triton         | heidelberg_spectralis | r     |  12 | 0.5    |        0.083  |   0.0002 |   1      |        0.25   |   0.0001 |   0.75   |       0.258  |   0.0001 |
| projected | E1_cross_device        | topcon_triton         | topcon_maestro2       | l     |  13 | 0.9231 |        0.0773 |   0.0001 |   1      |        0.2315 |   0.0001 |   0.9615 |       0.2451 |   0.0001 |
| projected | E1_cross_device        | topcon_triton         | topcon_maestro2       | r     |  13 | 0.6923 |        0.0762 |   0.0001 |   1      |        0.2293 |   0.0001 |   0.8462 |       0.2439 |   0.0001 |
| projected | E1_cross_device        | topcon_triton         | zeiss_cirrus          | l     |  13 | 0.8462 |        0.0761 |   0.0001 |   1      |        0.2307 |   0.0001 |   0.9231 |       0.2443 |   0.0001 |
| projected | E1_cross_device        | topcon_triton         | zeiss_cirrus          | r     |  13 | 0.6923 |        0.0769 |   0.0001 |   0.9231 |        0.229  |   0.0001 |   0.8231 |       0.2441 |   0.0001 |
| projected | E1_cross_device        | zeiss_cirrus          | heidelberg_spectralis | l     |  12 | 0.75   |        0.0829 |   0.0001 |   1      |        0.2497 |   0.0001 |   0.8611 |       0.2583 |   0.0001 |
| projected | E1_cross_device        | zeiss_cirrus          | heidelberg_spectralis | r     |  12 | 0.9167 |        0.0815 |   0.0001 |   1      |        0.2504 |   0.0001 |   0.9583 |       0.2575 |   0.0001 |
| projected | E1_cross_device        | zeiss_cirrus          | topcon_maestro2       | l     |  13 | 0.8462 |        0.0763 |   0.0001 |   1      |        0.2302 |   0.0001 |   0.9231 |       0.244  |   0.0001 |
| projected | E1_cross_device        | zeiss_cirrus          | topcon_maestro2       | r     |  13 | 0.9231 |        0.0757 |   0.0001 |   1      |        0.2302 |   0.0001 |   0.9615 |       0.2437 |   0.0001 |
| projected | E1_cross_device        | zeiss_cirrus          | topcon_triton         | l     |  13 | 0.7692 |        0.0772 |   0.0001 |   1      |        0.2313 |   0.0001 |   0.8846 |       0.2449 |   0.0001 |
| projected | E1_cross_device        | zeiss_cirrus          | topcon_triton         | r     |  13 | 0.5385 |        0.0764 |   0.0001 |   0.9231 |        0.2309 |   0.0001 |   0.7333 |       0.244  |   0.0001 |
| projected | E2_other_eye           | heidelberg_spectralis | heidelberg_spectralis | l->r  |  12 | 0.75   |        0.0844 |   0.0001 |   1      |        0.2508 |   0.0001 |   0.8611 |       0.2595 |   0.0001 |
| projected | E2_other_eye           | heidelberg_spectralis | heidelberg_spectralis | r->l  |  12 | 0.75   |        0.0835 |   0.0001 |   1      |        0.2499 |   0.0001 |   0.875  |       0.2589 |   0.0001 |
| projected | E2_other_eye           | topcon_maestro2       | topcon_maestro2       | l->r  |  13 | 0.9231 |        0.0769 |   0.0001 |   1      |        0.2323 |   0.0001 |   0.9487 |       0.245  |   0.0001 |
| projected | E2_other_eye           | topcon_maestro2       | topcon_maestro2       | r->l  |  13 | 0.8462 |        0.0775 |   0.0001 |   0.9231 |        0.2324 |   0.0001 |   0.9    |       0.2455 |   0.0001 |
| projected | E2_other_eye           | topcon_triton         | topcon_triton         | l->r  |  13 | 0.8462 |        0.0767 |   0.0001 |   1      |        0.2298 |   0.0001 |   0.8974 |       0.2443 |   0.0001 |
| projected | E2_other_eye           | topcon_triton         | topcon_triton         | r->l  |  13 | 0.7692 |        0.0767 |   0.0001 |   1      |        0.2307 |   0.0001 |   0.8718 |       0.2445 |   0.0001 |
| projected | E2_other_eye           | zeiss_cirrus          | zeiss_cirrus          | l->r  |  13 | 0.7692 |        0.0767 |   0.0001 |   0.9231 |        0.2307 |   0.0001 |   0.8654 |       0.2446 |   0.0001 |
| projected | E2_other_eye           | zeiss_cirrus          | zeiss_cirrus          | r->l  |  13 | 0.9231 |        0.0771 |   0.0001 |   1      |        0.2307 |   0.0001 |   0.9487 |       0.2446 |   0.0001 |
| projected | E1_cross_device_POOLED | all                   | all                   | all   | 300 | 0.804  |        0.0798 |   0.0001 |   0.9936 |        0.2402 |   0.0001 |   0.8984 |       0.2513 |   0.0001 |
| projected | E2_other_eye_POOLED    | all                   | all                   | all   | 102 | 0.8221 |        0.0787 |   0.0001 |   0.9808 |        0.2359 |   0.0001 |   0.896  |       0.2484 |   0.0001 |
| projected | E3_device_leakage      | all                   | all                   | all   | 102 | 0.27   |        0.25   | nan      | nan      |      nan      | nan      | nan      |     nan      | nan      |