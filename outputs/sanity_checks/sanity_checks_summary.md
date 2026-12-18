# Sanity checks (خروجی واقعی sanity_checks.py)

## 1) Permutation test (30 جایگشت برچسب آموزش؛ برچسب آزمون دست‌نخورده)

baseline کلاس اکثریت در آزمون = 0.622

                                      real_acc  real_macro_f1  perm_acc_mean  perm_acc_max  perm_f1_mean  perm_f1_max  n_permutations  majority_baseline_acc  empirical_p_value_macro_f1
model                                                                                                                                                                                   
Decision Tree                            0.985          0.984          0.535         0.585         0.498        0.544              30                  0.622                       0.032
NB: Gaussian+Categorical (mixed)         0.945          0.942          0.616         0.625         0.398        0.484              30                  0.622                       0.032
NB: GaussianNB (one-hot cats)            0.945          0.942          0.616         0.625         0.398        0.484              30                  0.622                       0.032
NB: CategoricalNB (10 quantile bins)     0.943          0.940          0.597         0.635         0.448        0.495              30                  0.622                       0.032

## 2) Reproducibility

28 از 28 فایل (CSVهای جدول‌ها + dt_tree_rules.txt) بین دو اجرای مستقل **بایت‌به‌بایت یکسان** بودند (همه‌ی فایل‌ها یکسان). جزئیات: `reproducibility_hashes.csv`.

## 3) حساسیت به مقادیر منفی دارایی

negative_assets              model  n_test  accuracy  f1_Rejected  f1_Approved  f1_macro  roc_auc  kmeans_k  kmeans_silhouette
           clip      Decision Tree    1281    0.9852       0.9804       0.9881    0.9842   0.9927       2.0             0.2793
           clip        Naive Bayes    1281    0.9430       0.9266       0.9534    0.9400   0.9897       2.0             0.2793
           clip FP Rule-Classifier    1281    0.8993       0.8605       0.9212    0.8909      NaN       2.0             0.2793
           drop      Decision Tree    1273    0.9796       0.9727       0.9837    0.9782   0.9766       2.0             0.2801
           drop        Naive Bayes    1273    0.9419       0.9237       0.9530    0.9384   0.9862       2.0             0.2801
           drop FP Rule-Classifier    1273    0.8908       0.8447       0.9158    0.8803      NaN       2.0             0.2801
           keep      Decision Tree    1281    0.9852       0.9804       0.9881    0.9842   0.9927       2.0             0.2793
           keep        Naive Bayes    1281    0.9430       0.9266       0.9534    0.9400   0.9897       2.0             0.2793
           keep FP Rule-Classifier    1281    0.8993       0.8605       0.9212    0.8909      NaN       2.0             0.2793