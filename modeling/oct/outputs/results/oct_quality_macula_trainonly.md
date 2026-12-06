# OCT representation quality (macula_trainonly, n = 11 people)

Exploratory. All fits leave-one-person-out. Chance and permutation p-values (n_perm = 10000) shown.

## Pooled results (mean over device pairs / eyes)

| eval                   |   ('top1', 'centred') |   ('top1', 'projected') |   ('top1', 'raw') |   ('mrr', 'centred') |   ('mrr', 'projected') |   ('mrr', 'raw') |   ('p_mrr', 'centred') |   ('p_mrr', 'projected') |   ('p_mrr', 'raw') |   ('chance_mrr', 'centred') |   ('chance_mrr', 'projected') |   ('chance_mrr', 'raw') |
|:-----------------------|----------------------:|------------------------:|------------------:|---------------------:|-----------------------:|-----------------:|-----------------------:|-------------------------:|-------------------:|----------------------------:|------------------------------:|------------------------:|
| E1_cross_device_POOLED |                0.436  |                  0.786  |            0.1705 |               0.5968 |                 0.8887 |           0.3479 |                 0.0001 |                   0.0001 |             0.0001 |                      0.2837 |                        0.2839 |                  0.2837 |
| E2_other_eye_POOLED    |                0.4784 |                  0.8011 |            0.4761 |               0.6318 |                 0.8766 |           0.6173 |                 0.0001 |                   0.0001 |             0.0001 |                      0.2792 |                        0.2797 |                  0.2791 |

## E3 device leakage (balanced accuracy of predicting device; lower after harmonisation is better)

| variant   |   top1 |   chance_top1 |
|:----------|-------:|--------------:|
| raw       | 0.9534 |          0.25 |
| centred   | 0.4057 |          0.25 |
| projected | 0.3068 |          0.25 |

**Best variant by mean E1 MRR: `projected`.** This choice was made on these 11 people (the same people used for all later evaluations), so later results are optimistic by selection.

## All rows

| variant   | eval                   | query_dev             | cand_dev              | eye   |   n |   top1 |   chance_top1 |   p_top1 |     top3 |   chance_top3 |   p_top3 |      mrr |   chance_mrr |    p_mrr |
|:----------|:-----------------------|:----------------------|:----------------------|:------|----:|-------:|--------------:|---------:|---------:|--------------:|---------:|---------:|-------------:|---------:|
| raw       | E1_cross_device        | heidelberg_spectralis | topcon_maestro2       | l     |  10 | 0.1    |        0.1    |   1      |   0.3    |        0.2999 |   0.8986 |   0.2943 |       0.2929 |   0.2804 |
| raw       | E1_cross_device        | heidelberg_spectralis | topcon_maestro2       | r     |  10 | 0.1    |        0.1006 |   0.773  |   0.4    |        0.3001 |   0.2666 |   0.3332 |       0.2934 |   0.2415 |
| raw       | E1_cross_device        | heidelberg_spectralis | topcon_triton         | l     |  10 | 0.4    |        0.0986 |   0.0076 |   0.6    |        0.3    |   0.0315 |   0.5603 |       0.2919 |   0.0008 |
| raw       | E1_cross_device        | heidelberg_spectralis | topcon_triton         | r     |  10 | 0.1    |        0.1006 |   0.7689 |   0.6    |        0.3031 |   0.0404 |   0.3536 |       0.294  |   0.2134 |
| raw       | E1_cross_device        | heidelberg_spectralis | zeiss_cirrus          | l     |  10 | 0.1    |        0.1    |   1      |   0.3    |        0.3    |   1      |   0.3119 |       0.2928 |   0.0784 |
| raw       | E1_cross_device        | heidelberg_spectralis | zeiss_cirrus          | r     |  10 | 0.2    |        0.1006 |   0.2188 |   0.3    |        0.3    |   1      |   0.3447 |       0.2933 |   0.144  |
| raw       | E1_cross_device        | topcon_maestro2       | heidelberg_spectralis | l     |  10 | 0.1    |        0.1    |   1      |   0.4    |        0.2996 |   0.2755 |   0.3023 |       0.2929 |   0.0628 |
| raw       | E1_cross_device        | topcon_maestro2       | heidelberg_spectralis | r     |  10 | 0.1    |        0.1    |   1      |   0.3    |        0.3    |   1      |   0.2929 |       0.2929 |   0.8283 |
| raw       | E1_cross_device        | topcon_maestro2       | topcon_triton         | l     |  11 | 0.0909 |        0.0909 |   1      |   0.2727 |        0.2727 |   1      |   0.2965 |       0.2746 |   0.0037 |
| raw       | E1_cross_device        | topcon_maestro2       | topcon_triton         | r     |  11 | 0.0909 |        0.0907 |   0.9107 |   0.2727 |        0.2721 |   0.7803 |   0.2797 |       0.2744 |   0.3106 |
| raw       | E1_cross_device        | topcon_maestro2       | zeiss_cirrus          | l     |  11 | 0.0909 |        0.0911 |   0.9069 |   0.3636 |        0.2726 |   0.2943 |   0.3127 |       0.2747 |   0.1336 |
| raw       | E1_cross_device        | topcon_maestro2       | zeiss_cirrus          | r     |  11 | 0.3636 |        0.0907 |   0.0044 |   0.4545 |        0.2726 |   0.0781 |   0.472  |       0.2743 |   0.0007 |
| raw       | E1_cross_device        | topcon_triton         | heidelberg_spectralis | l     |  10 | 0.3    |        0.098  |   0.0544 |   0.4    |        0.2989 |   0.3013 |   0.444  |       0.2913 |   0.0165 |
| raw       | E1_cross_device        | topcon_triton         | heidelberg_spectralis | r     |  10 | 0.2    |        0.1003 |   0.2425 |   0.4    |        0.3008 |   0.3501 |   0.3721 |       0.2931 |   0.1155 |
| raw       | E1_cross_device        | topcon_triton         | topcon_maestro2       | l     |  11 | 0.1818 |        0.0906 |   0.1537 |   0.3636 |        0.2723 |   0.158  |   0.3307 |       0.2743 |   0.0811 |
| raw       | E1_cross_device        | topcon_triton         | topcon_maestro2       | r     |  11 | 0.1818 |        0.0913 |   0.166  |   0.3636 |        0.2732 |   0.29   |   0.347  |       0.2748 |   0.0114 |
| raw       | E1_cross_device        | topcon_triton         | zeiss_cirrus          | l     |  11 | 0.0909 |        0.0909 |   1      |   0.2727 |        0.2727 |   1      |   0.2949 |       0.2746 |   0.0117 |
| raw       | E1_cross_device        | topcon_triton         | zeiss_cirrus          | r     |  11 | 0.2727 |        0.0908 |   0.0517 |   0.2727 |        0.2724 |   0.9107 |   0.3845 |       0.2745 |   0.0059 |
| raw       | E1_cross_device        | zeiss_cirrus          | heidelberg_spectralis | l     |  10 | 0.2    |        0.0995 |   0.2637 |   0.3    |        0.3    |   1      |   0.344  |       0.2927 |   0.0281 |
| raw       | E1_cross_device        | zeiss_cirrus          | heidelberg_spectralis | r     |  10 | 0.1    |        0.1    |   1      |   0.3    |        0.3    |   1      |   0.2929 |       0.2929 |   1      |
| raw       | E1_cross_device        | zeiss_cirrus          | topcon_maestro2       | l     |  11 | 0.0909 |        0.0904 |   0.7023 |   0.2727 |        0.2734 |   0.7842 |   0.3004 |       0.2743 |   0.2684 |
| raw       | E1_cross_device        | zeiss_cirrus          | topcon_maestro2       | r     |  11 | 0.2727 |        0.0911 |   0.0502 |   0.3636 |        0.2733 |   0.2603 |   0.4196 |       0.275  |   0.0056 |
| raw       | E1_cross_device        | zeiss_cirrus          | topcon_triton         | l     |  11 | 0.0909 |        0.0909 |   1      |   0.2727 |        0.2727 |   1      |   0.2797 |       0.2746 |   0.1658 |
| raw       | E1_cross_device        | zeiss_cirrus          | topcon_triton         | r     |  11 | 0.2727 |        0.0899 |   0.0152 |   0.2727 |        0.2727 |   1      |   0.3852 |       0.2741 |   0.0006 |
| raw       | E2_other_eye           | heidelberg_spectralis | heidelberg_spectralis | l->r  |  10 | 0.5    |        0.1009 |   0.0023 |   0.7    |        0.3001 |   0.0123 |   0.6426 |       0.2936 |   0.0004 |
| raw       | E2_other_eye           | heidelberg_spectralis | heidelberg_spectralis | r->l  |  10 | 0.4    |        0.0993 |   0.0104 |   0.8    |        0.2973 |   0.0014 |   0.6042 |       0.2919 |   0.0008 |
| raw       | E2_other_eye           | topcon_maestro2       | topcon_maestro2       | l->r  |  11 | 0.4545 |        0.0896 |   0.0016 |   0.6364 |        0.2713 |   0.0104 |   0.5694 |       0.2737 |   0.0005 |
| raw       | E2_other_eye           | topcon_maestro2       | topcon_maestro2       | r->l  |  11 | 0.3636 |        0.0905 |   0.0102 |   0.4545 |        0.2717 |   0.1325 |   0.5185 |       0.274  |   0.003  |
| raw       | E2_other_eye           | topcon_triton         | topcon_triton         | l->r  |  11 | 0.4545 |        0.0913 |   0.0021 |   0.4545 |        0.2737 |   0.1219 |   0.5593 |       0.2748 |   0.0008 |
| raw       | E2_other_eye           | topcon_triton         | topcon_triton         | r->l  |  11 | 0.5455 |        0.091  |   0.0001 |   0.7273 |        0.2743 |   0.0009 |   0.6789 |       0.2751 |   0.0001 |
| raw       | E2_other_eye           | zeiss_cirrus          | zeiss_cirrus          | l->r  |  11 | 0.5455 |        0.092  |   0.0005 |   0.6364 |        0.2741 |   0.0122 |   0.6584 |       0.2753 |   0.0001 |
| raw       | E2_other_eye           | zeiss_cirrus          | zeiss_cirrus          | r->l  |  11 | 0.5455 |        0.0908 |   0.0001 |   0.8182 |        0.2725 |   0.0004 |   0.7071 |       0.2743 |   0.0001 |
| raw       | E1_cross_device_POOLED | all                   | all                   | all   | 252 | 0.1705 |        0.0953 |   0.0001 |   0.3508 |        0.2865 |   0.0001 |   0.3479 |       0.2837 |   0.0001 |
| raw       | E2_other_eye_POOLED    | all                   | all                   | all   |  86 | 0.4761 |        0.0932 |   0.0001 |   0.6534 |        0.2794 |   0.0001 |   0.6173 |       0.2791 |   0.0001 |
| raw       | E3_device_leakage      | all                   | all                   | all   |  86 | 0.9534 |        0.25   | nan      | nan      |      nan      | nan      | nan      |     nan      | nan      |
| centred   | E1_cross_device        | heidelberg_spectralis | topcon_maestro2       | l     |  10 | 0.6    |        0.1004 |   0.0004 |   0.7    |        0.302  |   0.0081 |   0.7167 |       0.2933 |   0.0001 |
| centred   | E1_cross_device        | heidelberg_spectralis | topcon_maestro2       | r     |  10 | 0.4    |        0.099  |   0.0138 |   0.6    |        0.3008 |   0.0466 |   0.595  |       0.2928 |   0.002  |
| centred   | E1_cross_device        | heidelberg_spectralis | topcon_triton         | l     |  10 | 0.1    |        0.1004 |   0.65   |   0.3    |        0.2988 |   0.6232 |   0.3228 |       0.2926 |   0.3374 |
| centred   | E1_cross_device        | heidelberg_spectralis | topcon_triton         | r     |  10 | 0.1    |        0.101  |   0.6685 |   0.6    |        0.3028 |   0.044  |   0.3819 |       0.2943 |   0.1481 |
| centred   | E1_cross_device        | heidelberg_spectralis | zeiss_cirrus          | l     |  10 | 0.4    |        0.0999 |   0.0099 |   0.8    |        0.3006 |   0.0008 |   0.6167 |       0.293  |   0.0006 |
| centred   | E1_cross_device        | heidelberg_spectralis | zeiss_cirrus          | r     |  10 | 0.6    |        0.0997 |   0.0003 |   0.9    |        0.3027 |   0.0001 |   0.7292 |       0.2937 |   0.0001 |
| centred   | E1_cross_device        | topcon_maestro2       | heidelberg_spectralis | l     |  10 | 0.5    |        0.0991 |   0.0026 |   0.8    |        0.2991 |   0.0009 |   0.6733 |       0.2922 |   0.0003 |
| centred   | E1_cross_device        | topcon_maestro2       | heidelberg_spectralis | r     |  10 | 0.7    |        0.0999 |   0.0001 |   0.7    |        0.2999 |   0.0044 |   0.7593 |       0.293  |   0.0001 |
| centred   | E1_cross_device        | topcon_maestro2       | topcon_triton         | l     |  11 | 0.2727 |        0.0901 |   0.0685 |   0.5455 |        0.2705 |   0.0491 |   0.4684 |       0.2735 |   0.0135 |
| centred   | E1_cross_device        | topcon_maestro2       | topcon_triton         | r     |  11 | 0.5455 |        0.0912 |   0.0003 |   0.8182 |        0.2735 |   0.0004 |   0.6962 |       0.2748 |   0.0001 |
| centred   | E1_cross_device        | topcon_maestro2       | zeiss_cirrus          | l     |  11 | 0.6364 |        0.0903 |   0.0001 |   0.9091 |        0.2702 |   0.0003 |   0.7758 |       0.2735 |   0.0001 |
| centred   | E1_cross_device        | topcon_maestro2       | zeiss_cirrus          | r     |  11 | 0.5455 |        0.0927 |   0.0002 |   0.6364 |        0.2737 |   0.0073 |   0.6538 |       0.2757 |   0.0001 |
| centred   | E1_cross_device        | topcon_triton         | heidelberg_spectralis | l     |  10 | 0.2    |        0.0992 |   0.2565 |   0.4    |        0.2986 |   0.3429 |   0.3787 |       0.2918 |   0.1443 |
| centred   | E1_cross_device        | topcon_triton         | heidelberg_spectralis | r     |  10 | 0.4    |        0.0984 |   0.0174 |   0.5    |        0.3017 |   0.1537 |   0.5218 |       0.2926 |   0.0114 |
| centred   | E1_cross_device        | topcon_triton         | topcon_maestro2       | l     |  11 | 0.3636 |        0.0918 |   0.0133 |   0.6364 |        0.273  |   0.0104 |   0.5395 |       0.275  |   0.0026 |
| centred   | E1_cross_device        | topcon_triton         | topcon_maestro2       | r     |  11 | 0.5455 |        0.092  |   0.0002 |   0.7273 |        0.2743 |   0.0032 |   0.6561 |       0.2755 |   0.0001 |
| centred   | E1_cross_device        | topcon_triton         | zeiss_cirrus          | l     |  11 | 0.1818 |        0.092  |   0.2709 |   0.7273 |        0.2731 |   0.0021 |   0.4298 |       0.2751 |   0.0359 |
| centred   | E1_cross_device        | topcon_triton         | zeiss_cirrus          | r     |  11 | 0.5455 |        0.0907 |   0.0004 |   0.6364 |        0.2701 |   0.0133 |   0.6343 |       0.2737 |   0.0004 |
| centred   | E1_cross_device        | zeiss_cirrus          | heidelberg_spectralis | l     |  10 | 0.4    |        0.0983 |   0.0077 |   0.8    |        0.3007 |   0.001  |   0.6233 |       0.2921 |   0.0004 |
| centred   | E1_cross_device        | zeiss_cirrus          | heidelberg_spectralis | r     |  10 | 0.7    |        0.0993 |   0.0001 |   0.9    |        0.2987 |   0.0004 |   0.7917 |       0.2922 |   0.0001 |
| centred   | E1_cross_device        | zeiss_cirrus          | topcon_maestro2       | l     |  11 | 0.6364 |        0.0912 |   0.0002 |   0.8182 |        0.2721 |   0.0001 |   0.7576 |       0.2746 |   0.0001 |
| centred   | E1_cross_device        | zeiss_cirrus          | topcon_maestro2       | r     |  11 | 0.4545 |        0.092  |   0.0022 |   0.5455 |        0.2733 |   0.0535 |   0.5947 |       0.2752 |   0.0001 |
| centred   | E1_cross_device        | zeiss_cirrus          | topcon_triton         | l     |  11 | 0.2727 |        0.0901 |   0.0643 |   0.5455 |        0.273  |   0.0562 |   0.4859 |       0.2742 |   0.0103 |
| centred   | E1_cross_device        | zeiss_cirrus          | topcon_triton         | r     |  11 | 0.3636 |        0.091  |   0.0082 |   0.6364 |        0.273  |   0.0105 |   0.5201 |       0.2745 |   0.0026 |
| centred   | E2_other_eye           | heidelberg_spectralis | heidelberg_spectralis | l->r  |  10 | 0.5    |        0.1008 |   0.0015 |   0.8    |        0.3014 |   0.0007 |   0.6743 |       0.2939 |   0.0001 |
| centred   | E2_other_eye           | heidelberg_spectralis | heidelberg_spectralis | r->l  |  10 | 0.6    |        0.0979 |   0.0005 |   0.7    |        0.2971 |   0.01   |   0.6837 |       0.2913 |   0.0002 |
| centred   | E2_other_eye           | topcon_maestro2       | topcon_maestro2       | l->r  |  11 | 0.3636 |        0.0901 |   0.011  |   0.4545 |        0.2718 |   0.1468 |   0.5153 |       0.2741 |   0.0034 |
| centred   | E2_other_eye           | topcon_maestro2       | topcon_maestro2       | r->l  |  11 | 0.3636 |        0.0906 |   0.0143 |   0.6364 |        0.2711 |   0.0071 |   0.5337 |       0.2737 |   0.0025 |
| centred   | E2_other_eye           | topcon_triton         | topcon_triton         | l->r  |  11 | 0.5455 |        0.0912 |   0.0003 |   0.8182 |        0.2736 |   0.0002 |   0.6727 |       0.275  |   0.0002 |
| centred   | E2_other_eye           | topcon_triton         | topcon_triton         | r->l  |  11 | 0.5455 |        0.0916 |   0.0001 |   0.7273 |        0.2743 |   0.0016 |   0.6903 |       0.2752 |   0.0001 |
| centred   | E2_other_eye           | zeiss_cirrus          | zeiss_cirrus          | l->r  |  11 | 0.4545 |        0.0923 |   0.0006 |   0.8182 |        0.2737 |   0.0001 |   0.647  |       0.2755 |   0.0001 |
| centred   | E2_other_eye           | zeiss_cirrus          | zeiss_cirrus          | r->l  |  11 | 0.4545 |        0.0916 |   0.0015 |   0.8182 |        0.2731 |   0.0002 |   0.6372 |       0.2751 |   0.0001 |
| centred   | E1_cross_device_POOLED | all                   | all                   | all   | 252 | 0.436  |        0.0954 |   0.0001 |   0.6742 |        0.2865 |   0.0001 |   0.5968 |       0.2837 |   0.0001 |
| centred   | E2_other_eye_POOLED    | all                   | all                   | all   |  86 | 0.4784 |        0.0932 |   0.0001 |   0.7216 |        0.2795 |   0.0001 |   0.6318 |       0.2792 |   0.0001 |
| centred   | E3_device_leakage      | all                   | all                   | all   |  86 | 0.4057 |        0.25   | nan      | nan      |      nan      | nan      | nan      |     nan      | nan      |
| projected | E1_cross_device        | heidelberg_spectralis | topcon_maestro2       | l     |  10 | 0.9    |        0.099  |   0.0001 |   1      |        0.2978 |   0.0001 |   0.95   |       0.2918 |   0.0001 |
| projected | E1_cross_device        | heidelberg_spectralis | topcon_maestro2       | r     |  10 | 0.7    |        0.1007 |   0.0001 |   1      |        0.2996 |   0.0001 |   0.85   |       0.2932 |   0.0001 |
| projected | E1_cross_device        | heidelberg_spectralis | topcon_triton         | l     |  10 | 0.8    |        0.1004 |   0.0001 |   1      |        0.2998 |   0.0001 |   0.9    |       0.2931 |   0.0001 |
| projected | E1_cross_device        | heidelberg_spectralis | topcon_triton         | r     |  10 | 0.6    |        0.0999 |   0.0003 |   1      |        0.3002 |   0.0001 |   0.8    |       0.2927 |   0.0001 |
| projected | E1_cross_device        | heidelberg_spectralis | zeiss_cirrus          | l     |  10 | 0.6    |        0.1008 |   0.0006 |   1      |        0.3019 |   0.0001 |   0.7833 |       0.2942 |   0.0001 |
| projected | E1_cross_device        | heidelberg_spectralis | zeiss_cirrus          | r     |  10 | 0.8    |        0.1003 |   0.0001 |   1      |        0.3008 |   0.0001 |   0.9    |       0.2937 |   0.0001 |
| projected | E1_cross_device        | topcon_maestro2       | heidelberg_spectralis | l     |  10 | 0.9    |        0.0979 |   0.0001 |   1      |        0.3002 |   0.0001 |   0.95   |       0.2915 |   0.0001 |
| projected | E1_cross_device        | topcon_maestro2       | heidelberg_spectralis | r     |  10 | 0.9    |        0.101  |   0.0001 |   1      |        0.2989 |   0.0001 |   0.95   |       0.293  |   0.0001 |
| projected | E1_cross_device        | topcon_maestro2       | topcon_triton         | l     |  11 | 0.6364 |        0.0925 |   0.0001 |   0.9091 |        0.2739 |   0.0002 |   0.7955 |       0.276  |   0.0001 |
| projected | E1_cross_device        | topcon_maestro2       | topcon_triton         | r     |  11 | 0.8182 |        0.0919 |   0.0001 |   1      |        0.2748 |   0.0001 |   0.9091 |       0.2756 |   0.0001 |
| projected | E1_cross_device        | topcon_maestro2       | zeiss_cirrus          | l     |  11 | 1      |        0.0909 |   0.0001 |   1      |        0.2724 |   0.0001 |   1      |       0.2746 |   0.0001 |
| projected | E1_cross_device        | topcon_maestro2       | zeiss_cirrus          | r     |  11 | 0.9091 |        0.0914 |   0.0001 |   1      |        0.2736 |   0.0001 |   0.9545 |       0.275  |   0.0001 |
| projected | E1_cross_device        | topcon_triton         | heidelberg_spectralis | l     |  10 | 0.8    |        0.0991 |   0.0001 |   1      |        0.2991 |   0.0001 |   0.9    |       0.2921 |   0.0001 |
| projected | E1_cross_device        | topcon_triton         | heidelberg_spectralis | r     |  10 | 0.7    |        0.1002 |   0.0001 |   1      |        0.2995 |   0.0001 |   0.8333 |       0.293  |   0.0001 |
| projected | E1_cross_device        | topcon_triton         | topcon_maestro2       | l     |  11 | 0.6364 |        0.0913 |   0.0003 |   1      |        0.2728 |   0.0001 |   0.8182 |       0.2748 |   0.0001 |
| projected | E1_cross_device        | topcon_triton         | topcon_maestro2       | r     |  11 | 0.6364 |        0.0909 |   0.0001 |   1      |        0.2727 |   0.0001 |   0.8182 |       0.2743 |   0.0001 |
| projected | E1_cross_device        | topcon_triton         | zeiss_cirrus          | l     |  11 | 0.7273 |        0.0916 |   0.0001 |   1      |        0.2728 |   0.0001 |   0.8636 |       0.275  |   0.0001 |
| projected | E1_cross_device        | topcon_triton         | zeiss_cirrus          | r     |  11 | 0.7273 |        0.0904 |   0.0001 |   1      |        0.2726 |   0.0001 |   0.8485 |       0.2743 |   0.0001 |
| projected | E1_cross_device        | zeiss_cirrus          | heidelberg_spectralis | l     |  10 | 0.8    |        0.0999 |   0.0001 |   1      |        0.2996 |   0.0001 |   0.8833 |       0.2929 |   0.0001 |
| projected | E1_cross_device        | zeiss_cirrus          | heidelberg_spectralis | r     |  10 | 1      |        0.0997 |   0.0001 |   1      |        0.2987 |   0.0002 |   1      |       0.2922 |   0.0001 |
| projected | E1_cross_device        | zeiss_cirrus          | topcon_maestro2       | l     |  11 | 0.9091 |        0.0911 |   0.0001 |   1      |        0.2714 |   0.0001 |   0.9545 |       0.274  |   0.0001 |
| projected | E1_cross_device        | zeiss_cirrus          | topcon_maestro2       | r     |  11 | 0.9091 |        0.0934 |   0.0001 |   1      |        0.2732 |   0.0001 |   0.9545 |       0.2763 |   0.0001 |
| projected | E1_cross_device        | zeiss_cirrus          | topcon_triton         | l     |  11 | 0.7273 |        0.0918 |   0.0001 |   1      |        0.2731 |   0.0001 |   0.8636 |       0.2752 |   0.0001 |
| projected | E1_cross_device        | zeiss_cirrus          | topcon_triton         | r     |  11 | 0.7273 |        0.0908 |   0.0001 |   1      |        0.2719 |   0.0001 |   0.8485 |       0.2742 |   0.0001 |
| projected | E2_other_eye           | heidelberg_spectralis | heidelberg_spectralis | l->r  |  10 | 0.7    |        0.101  |   0.0001 |   0.9    |        0.3018 |   0.0006 |   0.825  |       0.294  |   0.0001 |
| projected | E2_other_eye           | heidelberg_spectralis | heidelberg_spectralis | r->l  |  10 | 0.8    |        0.1008 |   0.0001 |   1      |        0.2998 |   0.0001 |   0.8833 |       0.2933 |   0.0001 |
| projected | E2_other_eye           | topcon_maestro2       | topcon_maestro2       | l->r  |  11 | 0.8182 |        0.0903 |   0.0001 |   0.9091 |        0.2722 |   0.0001 |   0.8864 |       0.2742 |   0.0001 |
| projected | E2_other_eye           | topcon_maestro2       | topcon_maestro2       | r->l  |  11 | 0.8182 |        0.0913 |   0.0001 |   0.9091 |        0.2707 |   0.0001 |   0.8788 |       0.274  |   0.0001 |
| projected | E2_other_eye           | topcon_triton         | topcon_triton         | l->r  |  11 | 0.8182 |        0.0914 |   0.0001 |   0.9091 |        0.274  |   0.0001 |   0.8818 |       0.2751 |   0.0001 |
| projected | E2_other_eye           | topcon_triton         | topcon_triton         | r->l  |  11 | 0.8182 |        0.0916 |   0.0001 |   1      |        0.2738 |   0.0001 |   0.8939 |       0.2754 |   0.0001 |
| projected | E2_other_eye           | zeiss_cirrus          | zeiss_cirrus          | l->r  |  11 | 0.8182 |        0.0921 |   0.0001 |   0.9091 |        0.2746 |   0.0001 |   0.8818 |       0.2755 |   0.0001 |
| projected | E2_other_eye           | zeiss_cirrus          | zeiss_cirrus          | r->l  |  11 | 0.8182 |        0.0923 |   0.0001 |   0.9091 |        0.273  |   0.0001 |   0.8818 |       0.2758 |   0.0001 |
| projected | E1_cross_device_POOLED | all                   | all                   | all   | 252 | 0.786  |        0.0957 |   0.0001 |   0.9962 |        0.2863 |   0.0001 |   0.8887 |       0.2839 |   0.0001 |
| projected | E2_other_eye_POOLED    | all                   | all                   | all   |  86 | 0.8011 |        0.0939 |   0.0001 |   0.9307 |        0.28   |   0.0001 |   0.8766 |       0.2797 |   0.0001 |
| projected | E3_device_leakage      | all                   | all                   | all   |  86 | 0.3068 |        0.25   | nan      | nan      |      nan      | nan      | nan      |     nan      | nan      |