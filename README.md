# Πολυτροπική Βαθιά Μάθηση με Ανθεκτικότητα σε Ελλιπείς Τροπικότητες για την Ταξινόμηση Μοριακών Υποτύπων Καρκίνου του Μαστού

**Διπλωματική Εργασία**
Πανεπιστήμιο Πατρών, Πολυτεχνική Σχολή
Τμήμα Μηχανικών Ηλεκτρονικών Υπολογιστών και Πληροφορικής

| | |
|---|---|
| Συγγραφέας | Αλεξάκη Βασιλική |
| Επιβλέπων | Βασίλειος Μεγαλοοικονόμου |
| Επιτροπή | Βασίλειος Μεγαλοοικονόμου, Ζωή Λυγερού, Σπυρίδων Σιούτας |
| Ημερομηνία | Πάτρα, Σεπτέμβριος 2026 |

📄 Το πλήρες κείμενο της εργασίας: [`docs/VasilikiAlexakiThesis.pdf`](docs/VasilikiAlexakiThesis.pdf)

> **English summary.** Code for a multimodal deep learning classifier of the four main PAM50 breast cancer subtypes (LumA, LumB, Her2, Basal) on TCGA BRCA, combining RNA-seq gene expression, UNI tile embeddings from whole slide images, and structured clinical data. A Masked Modality Projection (MMP) mechanism estimates the tokens of missing modalities from the available ones via cross attention, so a single model serves all seven modality availability combinations.

---

## 1. Περιγραφή

Το αποθετήριο περιέχει τον κώδικα της διπλωματικής εργασίας. Υλοποιείται ένας πολυτροπικός ταξινομητής βαθιάς μάθησης (`MultimodalClassifier`) για τους τέσσερις κύριους υποτύπους PAM50 (LumA, LumB, Her2, Basal), ο οποίος συνδυάζει:

* γονιδιακή έκφραση (RNA-seq, TPM)
* αναπαραστάσεις πλακιδίων από εικόνες ολικής προβολής (WSI), μέσω UNI
* δομημένα κλινικά δεδομένα (PanCanAtlas και IHC)

Κεντρικό χαρακτηριστικό είναι η ρητή διαχείριση των ελλιπών τροπικοτήτων:

* Κάθε τροπικότητα κωδικοποιείται χωριστά και προβάλλεται σε κοινό χώρο σταθερού πλήθους tokens (8 tokens × 192 διαστάσεις).
* Ο μηχανισμός **Masked Modality Projection (MMP)** εκτιμά με cross attention τα tokens των απουσιαζουσών τροπικοτήτων από τις διαθέσιμες.
* Ασύμμετρο **modality dropout** εξομοιώνει την απουσία κατά την εκπαίδευση.
* Επικουρική απώλεια ανά τροπικότητα περιορίζει την κυριαρχία των γονιδιωματικών.

Το ίδιο μοντέλο εξυπηρετεί και τους επτά μη κενούς συνδυασμούς διαθεσιμότητας, χωρίς επανεκπαίδευση ή αλλαγή αρχιτεκτονικής.

**Δεδομένα:** TCGA BRCA, 907 ασθενείς (906 με γονιδιωματικά, 898 με κλινικά, 546 με εικόνα). Η κλάση Normal like αποκλείεται (βλ. `pipeline_config.py`).

### Κύρια αποτελέσματα

5-fold CV, σταθερό σύνολο ελέγχου 134 ασθενών:

| Σενάριο διαθεσιμότητας | Macro F1 |
|---|---|
| Πλήρης διαθεσιμότητα | 0,8711 ± 0,0171 |
| Μόνο γονιδιωματικά | 0,8566 ± 0,0060 |
| Χωρίς γονιδιωματικά (εικόνα και κλινικά) | 0,6140 ± 0,0243 (ανάκτηση 70,5% της επίδοσης αναφοράς) |
| Βασική διαμέριση (140 ασθενείς ελέγχου) | 0,8335 |

Το κριτήριο αποδοχής της συγχώνευσης ικανοποιείται.

---

## 2. Δομή αποθετηρίου

```
Preprocessing/
  build_pam50_labels.py        Ετικέτες PAM50 (πρωτεύουσα και εφεδρική πηγή)
  build_genomics_matrix.py     STAR RNA-seq TSV (GDC) σε πίνακα [P, G] TPM
  extract_image_features.py    WSI (.svs) σε UNI embeddings 1.024 διαστάσεων
  preprocessing_multimodal.py  Συγχώνευση τροπικοτήτων, μάσκα διαθεσιμότητας
  prepare_splits.py            Διαχωρισμός 70/15/15 και fit μετασχηματιστών
                               στο σύνολο εκπαίδευσης (GenomicsTransformer,
                               MedianImputer, StandardScaler)
  prepare_cv_splits.py         Σταθερό σύνολο ελέγχου 15% και 5 αναδιπλώσεις
  evaluate_cv.py               Συγκέντρωση αποτελεσμάτων CV ανά fold
  diagnose_clinical_merge.py   Έλεγχος συγχώνευσης κλινικών πινάκων
  check_pam50_gene_overlap.py  Κάλυψη των 50 γονιδίων PAM50 στην επιλογή

MMPmodel/
  pipeline_config.py           Σταθερές (κλάσεις, seeds, ονόματα αρχείων)
  dataset.py                   MultimodalDataset, collate_fn, load_split
  model.py                     MultimodalClassifier και MultimodalLoss
  training.py                  Trainer, class weights, scheduler
  validation.py                evaluate(): metrics και confusion matrix
  testing.py                   Αξιολόγηση στο σύνολο ελέγχου και robustness
  train_ablation.py            Εκπαίδευση των 4 παραλλαγών ablation
  aggregate_ablation_cv.py     Μέσος όρος ± τυπική απόκλιση ανά παραλλαγή
  ensemble_test.py             Συνδυασμός προβλέψεων (μέσος όρος softmax)
  diagnostic_robustness.py     Robustness, όριο τύχης, κριτήριο αποδοχής
  analyze_image_aux.py         Fused image only έναντι aux head εικόνας
  analyze_genomics_only.py     Metrics ανά κλάση για genomics only
  diagnose_image_embeddings.py Linear probe και kNN στα ακατέργαστα UNI
  probe_image_mil.py           Αυτόνομος εικονιστικός ταξινομητής (mean, attention)

docs/
  VasilikiAlexakiThesis.pdf    Το κείμενο της διπλωματικής εργασίας
```

### Αντιστοίχιση με τα κεφάλαια της εργασίας

| Κεφάλαιο | Αρχεία |
|---|---|
| 3 | `Preprocessing/` (δεδομένα, επιλογή χαρακτηριστικών, διαχωρισμός) |
| 4 | `model.py` (encoders, tokenization, MMP, modality dropout, απώλεια) |
| 5 | `training.py`, `testing.py`, `train_ablation.py`, `aggregate_ablation_cv.py`, `diagnostic_robustness.py` |
| 6 | `analyze_image_aux.py`, `probe_image_mil.py`, `diagnose_image_embeddings.py` |

---

## 3. Περιβάλλον

Python 3.10 ή νεότερο, PyTorch με CUDA.

```bash
python -m venv venv
source venv/bin/activate
export PYTHONPATH=$PYTHONPATH:.:MMPmodel
pip install -r requirements.txt
```

Το `scikit-image` είναι προαιρετικό (φιλτράρισμα ιστού). Το `openslide-python` χρειάζεται για ανάγνωση WSI και τα `timm`, `huggingface_hub` για την εξαγωγή UNI.

Η εκπαίδευση έγινε σε GPU NVIDIA RTX 4090 με Automatic Mixed Precision. Το μοντέλο UNI ([MahmoodLab/uni](https://huggingface.co/MahmoodLab/uni)) απαιτεί αποδοχή των όρων χρήσης στο Hugging Face.

---

## 4. Δεδομένα

Τα δεδομένα **δεν** περιλαμβάνονται στο αποθετήριο λόγω όγκου (WSI embeddings περίπου 7,5 GB, ακατέργαστα περίπου 6,6 GB) και λόγω των όρων χρήσης του TCGA και του UNI. Ανακτώνται από τις αρχικές πηγές:

* [GDC Data Portal](https://portal.gdc.cancer.gov/) (RNA-seq, WSI)
* [cBioPortal](https://www.cbioportal.org/) (κλινικά PanCanAtlas)

Στο αποθετήριο περιλαμβάνονται μόνο:

* `data/splits_v10_tumor_only_cv/`: τα metadata διαχωρισμού (`cv_metadata.json` και `split_metadata.json` ανά fold), που τεκμηριώνουν τη σύσταση των συνόλων εκπαίδευσης, επικύρωσης και ελέγχου.
* `data/raw/manifests/`: αρχεία manifest του GDC για την ανάκτηση των δεδομένων.

Αναμενόμενη πλήρης διάταξη για την εκτέλεση:

```
data/raw/genomic/        Αρχεία STAR (GDC), φάκελος UUID ανά αρχείο
data/raw/manifests/      GDC manifest αρχείων
data/raw/clinical/       brca_tcga_pan_can_atlas_2018_clinical_data.tsv
                         TCGA.BRCA.sampleMap_BRCA_clinicalMatrix
data/raw/labels/         pam50_labels_brca.tsv (παράγεται στο βήμα 5.1)
data/processed/images/   UNI embeddings ανά ασθενή (.npy, μορφή tiles)
```

Στα γονιδιωματικά και στις εικόνες χρησιμοποιούνται μόνο δείγματα όγκου (κωδικοί δείγματος 01 και 06 του TCGA).

---

## 5. Ροή εκτέλεσης

Οι εντολές εκτελούνται από τη ρίζα του αποθετηρίου.

### 5.1 Ετικέτες PAM50

```bash
python Preprocessing/build_pam50_labels.py \
    --clinical_matrix data/raw/clinical/TCGA.BRCA.sampleMap_BRCA_clinicalMatrix \
    --patient_file    data/raw/clinical/brca_tcga_pan_can_atlas_2018_clinical_data.tsv \
    --out             data/raw/labels/pam50_labels_brca.tsv
```

### 5.2 Πίνακας γονιδιακής έκφρασης

```bash
python Preprocessing/build_genomics_matrix.py \
    --data_dir   data/raw/genomic \
    --manifest   data/raw/manifests/genomics_manifest.txt \
    --output_dir data/processed/genomics
```

### 5.3 Εικονιστικά χαρακτηριστικά (UNI, μορφή tiles)

```bash
python Preprocessing/extract_image_features.py \
    --input_dir  data/raw/images \
    --output_dir data/processed/images \
    --image_mode tiles
```

Παράμετροι εξαγωγής: target_mpp 0,5, πλακίδια 256×256 χωρίς επικάλυψη, tissue_ratio 0,40, saturation_thresh 0,05, έως 500 πλακίδια ανά πλάκα και 2.000 ανά ασθενή, stain_norm none, seed 42.

### 5.4 Συγχώνευση τροπικοτήτων

Επιμελημένη κλινική διαδρομή, μόνο δείγματα όγκου:

```bash
python Preprocessing/preprocessing_multimodal.py \
    --genomics_dir          data/processed/genomics \
    --patient_clinical_file data/raw/clinical/brca_tcga_pan_can_atlas_2018_clinical_data.tsv \
    --ihc_file              data/raw/clinical/TCGA.BRCA.sampleMap_BRCA_clinicalMatrix \
    --image_dir             data/processed/images \
    --image_manifest        data/processed/images/image_feature_manifest.csv \
    --labels_path           data/raw/labels/pam50_labels_brca.tsv \
    --output_dir            data/processed/multimodal_v10_tumor_only \
    --image_mode            tiles \
    --default_image_dim     1024
```

Η κλινική τροπικότητα έχει 114 διαστάσεις (20 μεταβλητές, 15 κατηγορικές σε 109 one hot στήλες και 5 αριθμητικές). Τα τέσσερα μοριακά μεγέθη του PanCanAtlas (FRACTION_GENOME_ALTERED, MUTATION_COUNT, TMB_NONSYNONYMOUS, ANEUPLOIDY_SCORE) **δεν** περιλαμβάνονται.

### 5.5 Βασική διαμέριση (single split)

```bash
python Preprocessing/prepare_splits.py \
    --pkl data/processed/multimodal_v10_tumor_only/multimodal_samples.pkl \
    --out data/splits_v10_tumor_only
```

Η επιλογή γονιδίων είναι αμιγώς δεδομενοκεντρική: φραγμός διακύμανσης, ANOVA F test (top 1.000), φιλτράρισμα συσχέτισης |r| > 0,75, StandardScaler. Το `--genomics_gene_names` δεν χρησιμοποιείται, ώστε η υποχρεωτική διατήρηση των 50 γονιδίων PAM50 να παραμένει ανενεργή.

### 5.6 Διασταυρούμενη επικύρωση (σταθερό σύνολο ελέγχου, 5 αναδιπλώσεις)

```bash
python Preprocessing/prepare_cv_splits.py \
    --pkl data/processed/multimodal_v10_tumor_only/multimodal_samples.pkl \
    --out data/splits_v10_tumor_only_cv \
    --folds 5
```

Οι μετασχηματιστές προσαρμόζονται ανεξάρτητα σε κάθε αναδίπλωση, οπότε το πλήθος γονιδίων ποικίλλει ελαφρά ανά αναδίπλωση.

### 5.7 Κύριο μοντέλο (single split)

```bash
python MMPmodel/training.py \
    --splits data/splits_v10_tumor_only \
    --out runs/exp14_tumor_only_final \
    --epochs 50 --batch 32 --lr 1e-4 --dropout 0.30 --seed 0 \
    --image_aggregation mean \
    --aux_loss_weight 1.0 \
    --genomics_dropout_prob 0.3 \
    --image_dropout_prob 0.1 \
    --modality_dropout_prob 0.30 \
    --class_weight_max_ratio 3.0 \
    --token_mlp_hidden_dim 128

python MMPmodel/testing.py \
    --splits data/splits_v10_tumor_only \
    --ckpt   runs/exp14_tumor_only_final/checkpoints/checkpoint_best.pt \
    --out    runs/exp14_tumor_only_final

python MMPmodel/diagnostic_robustness.py \
    --splits data/splits_v10_tumor_only \
    --ckpt   runs/exp14_tumor_only_final/checkpoints/checkpoint_best.pt
```

### 5.8 Πλήρες ablation με 5-fold CV (4 παραλλαγές × 5 αναδιπλώσεις = 20 runs)

```bash
for k in 0 1 2 3 4; do
    echo "=== Fold $k ==="
    python MMPmodel/train_ablation.py \
        --splits data/splits_v10_tumor_only_cv/fold_$k \
        --out runs/ablation_cv_v10_final/fold_$k \
        --epochs 50 --batch 32 --lr 1e-4 --dropout 0.30 \
        --image_aggregation mean \
        --aux_loss_weight 1.0 \
        --genomics_dropout_prob 0.3 \
        --image_dropout_prob 0.1 \
        --modality_dropout_prob 0.30 \
        --class_weight_max_ratio 3.0 \
        --token_mlp_hidden_dim 128
done
```

Παραλλαγές (`--variant`): `dropout`, `dropout_lp`, `dropout_lp_align`, `mmp`. Η τελική μέθοδος είναι η παραλλαγή `mmp` (cross attention και alignment loss). Η παράμετρος `token_mlp_hidden_dim` επηρεάζει μόνο την παραλλαγή `mmp`.

### 5.9 Συγκέντρωση αποτελεσμάτων επικύρωσης

```bash
python MMPmodel/aggregate_ablation_cv.py \
    --cv_dir runs/ablation_cv_v10_final --n_folds 5
cat runs/ablation_cv_v10_final/ablation_cv_summary.json
```

### 5.10 Αξιολόγηση στο σύνολο ελέγχου ανά παραλλαγή

```bash
for variant in dropout dropout_lp dropout_lp_align mmp; do
    for k in 0 1 2 3 4; do
        python MMPmodel/testing.py \
            --splits data/splits_v10_tumor_only_cv/fold_$k \
            --ckpt   runs/ablation_cv_v10_final/fold_$k/$variant/checkpoints/checkpoint_best.pt \
            --out    runs/ablation_cv_v10_final_eval_$variant/fold_$k
    done
done
```

### 5.11 Τελική συγκέντρωση ανά παραλλαγή (αποτελέσματα Κεφαλαίου 5)

```bash
for variant in dropout dropout_lp dropout_lp_align mmp; do
    echo "############### $variant ###############"
    python Preprocessing/evaluate_cv.py \
        --cv_dir runs/ablation_cv_v10_final_eval_$variant --n_folds 5
done
```

### 5.12 Διαγνωστικά εικόνας (Κεφάλαιο 6)

```bash
python MMPmodel/analyze_image_aux.py \
    --splits data/splits_v10_tumor_only \
    --ckpt   runs/exp14_tumor_only_final/checkpoints/checkpoint_best.pt

python MMPmodel/diagnose_image_embeddings.py --splits data/splits_v10_tumor_only
python MMPmodel/probe_image_mil.py --splits data/splits_v10_tumor_only --pooling mean
python MMPmodel/probe_image_mil.py --splits data/splits_v10_tumor_only --pooling attention
```

---

## 6. Τελική διαμόρφωση υπερπαραμέτρων

| Υπερπαράμετρος | Τιμή |
|---|---|
| encoder_hidden_dim, projection_dim | 256, 192 |
| num_modality_tokens, num_agg_tokens | 8, 8 |
| κεφαλές προσοχής (προβολή, συγχώνευση) | 4, 4 |
| image_aggregation | mean |
| projection_type | cross_attention |
| token_mlp_hidden_dim | 128 |
| dropout | 0,30 |
| modality dropout (γονιδιωματικά, εικόνα, κλινικά) | 0,30, 0,10, 0,30 |
| align_loss_weight | 0,10 |
| aux_loss_weight | 1,0 |
| class_weight_max_ratio | 3,0 |
| focal_gamma, label_smoothing | 0, 0 |
| learning rate, weight decay (AdamW) | 1e-4, 1e-4 |
| batch_size, μέγιστες εποχές | 32, 50 |
| πρόωρος τερματισμός, μείωση ρυθμού | 10, 5 εποχές |
| όριο νόρμας κλίσεων | 1,0 |
| seed εκπαίδευσης, seed διαχωρισμού | 0, 42 |

Διαστάσεις εισόδου: γονιδιωματικά περίπου 741, κλινικά 114, εικόνα N × 1.024.

---

## 7. Αναπαραγωγιμότητα και αποφυγή διαρροής πληροφορίας

* Ο διαχωρισμός γίνεται μία φορά και αποθηκεύεται σε `.pkl`. Τα scripts εκπαίδευσης και ελέγχου δεν επαναδιαχωρίζουν.
* Ο `GenomicsTransformer`, ο `MedianImputer` και ο `StandardScaler` προσαρμόζονται μόνο στους ασθενείς εκπαίδευσης (και ανά αναδίπλωση στη CV).
* Το σύνολο ελέγχου φορτώνεται μόνο από το `testing.py` και τα διαγνωστικά.
* Τα class weights υπολογίζονται μόνο από το σύνολο εκπαίδευσης.
* Οι έλεγχοι `assert_no_overlap` και `LeakageError` αποτρέπουν επικάλυψη ασθενών.
* Το seed εκπαίδευσης (`--seed`) δεν επηρεάζει τη σύνθεση των συνόλων.
* Η συμπλήρωση διαμέσου των κλινικών και η κωδικοποίηση one hot γίνονται πριν τον διαχωρισμό (ήπια transductive προεπεξεργασία, βλ. §6.6.2 της εργασίας).

---

## 8. Έξοδοι

Ανά πείραμα, στον φάκελο `--out`:

| Αρχείο | Περιεχόμενο |
|---|---|
| `checkpoints/checkpoint_best.pt` | Βέλτιστο checkpoint (val macro F1) |
| `checkpoints/checkpoint_latest.pt` | Τελευταίο checkpoint |
| `logs/train.log`, `logs/history.json` | Καταγραφή εκπαίδευσης |
| `plots/` | Καμπύλες και confusion matrices |
| `run_config.json` | Υπερπαράμετροι και πληροφορία διαχωρισμού |
| `test_predictions.csv` | Προβλέψεις συνόλου ελέγχου (`testing.py`) |
| `confusion_matrix_test.png` | Confusion matrix συνόλου ελέγχου |

Ablation: `ablation_summary.json` ανά fold, `ablation_cv_summary.json` συνολικά.
CV: `cv_summary.json` (`evaluate_cv.py`).

---

## 9. Σημειώσεις χρήσης

* Τα scripts εισάγουν το `pipeline_config.py` και τα `dataset`, `model`, `training` μεταξύ τους. Εκτελέστε τα με το `MMPmodel/` στο `PYTHONPATH`.
* Το `check_pam50_gene_overlap.py` απαιτεί πρόσβαση στο Ensembl REST API και το `build_genomics_matrix.py` στο GDC API.
* Οι προεπιλογές του `ModelConfig` είναι τιμές αναφοράς. Οι πραγματικές διαστάσεις ορίζονται δυναμικά από τα δεδομένα (`dataset.get_dims()`).
* Τα 20 runs της μελέτης ablation είναι χρονοβόρα.

---

## 10. Άδεια και αναφορά

Τα δεδομένα TCGA υπόκεινται στους όρους χρήσης του GDC και του cBioPortal. Το UNI διανέμεται με τους όρους του MahmoodLab. Ο κώδικας προορίζεται για ακαδημαϊκή χρήση και **δεν αποτελεί ιατρικό προϊόν**.

Αναφορά:

> Β. Αλεξάκη, «Πολυτροπική Βαθιά Μάθηση με Ανθεκτικότητα σε Ελλιπείς Τροπικότητες για την Ταξινόμηση Μοριακών Υποτύπων Καρκίνου του Μαστού», Διπλωματική Εργασία, Τμήμα Μηχανικών Ηλεκτρονικών Υπολογιστών και Πληροφορικής, Πανεπιστήμιο Πατρών, Σεπτέμβριος 2026.
