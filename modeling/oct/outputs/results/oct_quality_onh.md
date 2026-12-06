# OCT representation quality (onh, n = 13 people)

Exploratory. All fits leave-one-person-out. Chance and permutation p-values (n_perm = 10000) shown.

## Pooled results (mean over device pairs / eyes)

| eval                   |   ('top1', 'centred') |   ('top1', 'projected') |   ('top1', 'raw') |   ('mrr', 'centred') |   ('mrr', 'projected') |   ('mrr', 'raw') |   ('p_mrr', 'centred') |   ('p_mrr', 'projected') |   ('p_mrr', 'raw') |   ('chance_mrr', 'centred') |   ('chance_mrr', 'projected') |   ('chance_mrr', 'raw') |
|:-----------------------|----------------------:|------------------------:|------------------:|---------------------:|-----------------------:|-----------------:|-----------------------:|-------------------------:|-------------------:|----------------------------:|------------------------------:|------------------------:|
| E1_cross_device_POOLED |                0.3333 |                  0.2917 |            0.0833 |               0.5347 |                 0.5478 |           0.2614 |                 0.0001 |                   0.0001 |             0.3502 |                      0.2585 |                        0.2583 |                  0.2586 |
| E2_other_eye_POOLED    |                0.5048 |                  0.7035 |            0.5641 |               0.6835 |                 0.8451 |           0.6905 |                 0.0001 |                   0.0001 |             0.0001 |                      0.2519 |                        0.2518 |                  0.252  |

## E3 device leakage (balanced accuracy of predicting device; lower after harmonisation is better)

| variant   |   top1 |   chance_top1 |
|:----------|-------:|--------------:|
| raw       | 0.9583 |           0.5 |
| centred   | 0.6763 |           0.5 |
| projected | 0.5096 |           0.5 |

**Best variant by mean E1 MRR: `projected`.** This choice was made on these 13 people (the same people used for all later evaluations), so later results are optimistic by selection.

## All rows

| variant   | eval                   | query_dev             | cand_dev              | eye   |   n |   top1 |   chance_top1 |   p_top1 |     top3 |   chance_top3 |   p_top3 |      mrr |   chance_mrr |    p_mrr |
|:----------|:-----------------------|:----------------------|:----------------------|:------|----:|-------:|--------------:|---------:|---------:|--------------:|---------:|---------:|-------------:|---------:|
| raw       | E1_cross_device        | heidelberg_spectralis | zeiss_cirrus          | l     |  12 | 0.0833 |        0.0836 |   0.7327 |   0.25   |        0.25   |   1      |   0.2612 |       0.2587 |   0.3684 |
| raw       | E1_cross_device        | heidelberg_spectralis | zeiss_cirrus          | r     |  12 | 0.0833 |        0.0829 |   0.9144 |   0.3333 |        0.2496 |   0.2615 |   0.267  |       0.2584 |   0.2401 |
| raw       | E1_cross_device        | zeiss_cirrus          | heidelberg_spectralis | l     |  12 | 0.0833 |        0.0833 |   1      |   0.25   |        0.25   |   1      |   0.2586 |       0.2586 |   0.9102 |
| raw       | E1_cross_device        | zeiss_cirrus          | heidelberg_spectralis | r     |  12 | 0.0833 |        0.0833 |   1      |   0.25   |        0.25   |   1      |   0.2586 |       0.2586 |   1      |
| raw       | E2_other_eye           | heidelberg_spectralis | heidelberg_spectralis | l->r  |  12 | 0.6667 |        0.0827 |   0.0001 |   0.9167 |        0.249  |   0.0001 |   0.7944 |       0.2579 |   0.0001 |
| raw       | E2_other_eye           | heidelberg_spectralis | heidelberg_spectralis | r->l  |  12 | 0.6667 |        0.0829 |   0.0001 |   0.9167 |        0.25   |   0.0001 |   0.7917 |       0.2584 |   0.0001 |
| raw       | E2_other_eye           | zeiss_cirrus          | zeiss_cirrus          | l->r  |  13 | 0.4615 |        0.0787 |   0.0001 |   0.5385 |        0.2334 |   0.0046 |   0.5827 |       0.2464 |   0.0001 |
| raw       | E2_other_eye           | zeiss_cirrus          | zeiss_cirrus          | r->l  |  13 | 0.4615 |        0.0775 |   0.0001 |   0.6154 |        0.2317 |   0.001  |   0.593  |       0.2453 |   0.0001 |
| raw       | E1_cross_device_POOLED | all                   | all                   | all   |  48 | 0.0833 |        0.0833 |   0.7141 |   0.2708 |        0.2499 |   0.2615 |   0.2614 |       0.2586 |   0.3502 |
| raw       | E2_other_eye_POOLED    | all                   | all                   | all   |  50 | 0.5641 |        0.0805 |   0.0001 |   0.7468 |        0.241  |   0.0001 |   0.6905 |       0.252  |   0.0001 |
| raw       | E3_device_leakage      | all                   | all                   | all   |  50 | 0.9583 |        0.5    | nan      | nan      |      nan      | nan      | nan      |     nan      | nan      |
| centred   | E1_cross_device        | heidelberg_spectralis | zeiss_cirrus          | l     |  12 | 0.1667 |        0.0836 |   0.2468 |   0.6667 |        0.2517 |   0.0005 |   0.4452 |       0.2593 |   0.0023 |
| centred   | E1_cross_device        | heidelberg_spectralis | zeiss_cirrus          | r     |  12 | 0.4167 |        0.0837 |   0.0024 |   0.6667 |        0.2488 |   0.001  |   0.58   |       0.2582 |   0.0003 |
| centred   | E1_cross_device        | zeiss_cirrus          | heidelberg_spectralis | l     |  12 | 0.3333 |        0.0821 |   0.0095 |   0.5    |        0.25   |   0.0494 |   0.4948 |       0.2579 |   0.0022 |
| centred   | E1_cross_device        | zeiss_cirrus          | heidelberg_spectralis | r     |  12 | 0.4167 |        0.0831 |   0.0022 |   0.75   |        0.25   |   0.0004 |   0.6188 |       0.2584 |   0.0003 |
| centred   | E2_other_eye           | heidelberg_spectralis | heidelberg_spectralis | l->r  |  12 | 0.5    |        0.0824 |   0.0002 |   0.9167 |        0.2482 |   0.0001 |   0.6972 |       0.2573 |   0.0001 |
| centred   | E2_other_eye           | heidelberg_spectralis | heidelberg_spectralis | r->l  |  12 | 0.75   |        0.0827 |   0.0001 |   1      |        0.2498 |   0.0001 |   0.8472 |       0.2581 |   0.0001 |
| centred   | E2_other_eye           | zeiss_cirrus          | zeiss_cirrus          | l->r  |  13 | 0.3846 |        0.0794 |   0.0005 |   0.7692 |        0.2341 |   0.0001 |   0.5955 |       0.2469 |   0.0001 |
| centred   | E2_other_eye           | zeiss_cirrus          | zeiss_cirrus          | r->l  |  13 | 0.3846 |        0.0778 |   0.0005 |   0.6923 |        0.2314 |   0.0003 |   0.5942 |       0.2454 |   0.0001 |
| centred   | E1_cross_device_POOLED | all                   | all                   | all   |  48 | 0.3333 |        0.0831 |   0.0001 |   0.6458 |        0.2501 |   0.0001 |   0.5347 |       0.2585 |   0.0001 |
| centred   | E2_other_eye_POOLED    | all                   | all                   | all   |  50 | 0.5048 |        0.0806 |   0.0001 |   0.8446 |        0.2409 |   0.0001 |   0.6835 |       0.2519 |   0.0001 |
| centred   | E3_device_leakage      | all                   | all                   | all   |  50 | 0.6763 |        0.5    | nan      | nan      |      nan      | nan      | nan      |     nan      | nan      |
| projected | E1_cross_device        | heidelberg_spectralis | zeiss_cirrus          | l     |  12 | 0.25   |        0.0836 |   0.0778 |   0.75   |        0.25   |   0.0006 |   0.5251 |       0.2589 |   0.0018 |
| projected | E1_cross_device        | heidelberg_spectralis | zeiss_cirrus          | r     |  12 | 0.1667 |        0.0821 |   0.258  |   0.75   |        0.2487 |   0.0005 |   0.5104 |       0.2578 |   0.0023 |
| projected | E1_cross_device        | zeiss_cirrus          | heidelberg_spectralis | l     |  12 | 0.4167 |        0.0835 |   0.0015 |   0.75   |        0.2494 |   0.0004 |   0.5918 |       0.2584 |   0.0001 |
| projected | E1_cross_device        | zeiss_cirrus          | heidelberg_spectralis | r     |  12 | 0.3333 |        0.0832 |   0.0087 |   0.75   |        0.2488 |   0.0004 |   0.5639 |       0.2582 |   0.0002 |
| projected | E2_other_eye           | heidelberg_spectralis | heidelberg_spectralis | l->r  |  12 | 0.8333 |        0.0827 |   0.0001 |   1      |        0.2475 |   0.0001 |   0.9028 |       0.2577 |   0.0001 |
| projected | E2_other_eye           | heidelberg_spectralis | heidelberg_spectralis | r->l  |  12 | 0.75   |        0.0823 |   0.0001 |   1      |        0.2496 |   0.0001 |   0.875  |       0.2579 |   0.0001 |
| projected | E2_other_eye           | zeiss_cirrus          | zeiss_cirrus          | l->r  |  13 | 0.6154 |        0.0783 |   0.0001 |   1      |        0.2312 |   0.0001 |   0.8077 |       0.246  |   0.0001 |
| projected | E2_other_eye           | zeiss_cirrus          | zeiss_cirrus          | r->l  |  13 | 0.6154 |        0.0781 |   0.0001 |   1      |        0.2318 |   0.0001 |   0.7949 |       0.2457 |   0.0001 |
| projected | E1_cross_device_POOLED | all                   | all                   | all   |  48 | 0.2917 |        0.0831 |   0.0001 |   0.75   |        0.2492 |   0.0001 |   0.5478 |       0.2583 |   0.0001 |
| projected | E2_other_eye_POOLED    | all                   | all                   | all   |  50 | 0.7035 |        0.0804 |   0.0001 |   1      |        0.24   |   0.0001 |   0.8451 |       0.2518 |   0.0001 |
| projected | E3_device_leakage      | all                   | all                   | all   |  50 | 0.5096 |        0.5    | nan      | nan      |      nan      | nan      | nan      |     nan      | nan      |