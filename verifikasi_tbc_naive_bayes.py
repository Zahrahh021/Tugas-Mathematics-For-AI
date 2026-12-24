def hitung_metrik_skrining(jumlah_pasien, prevalensi, sensitivitas, fpr):
    pasien_sakit = round(jumlah_pasien * prevalensi)
    pasien_sehat = jumlah_pasien - pasien_sakit

    tp = round(pasien_sakit * sensitivitas)
    fn = pasien_sakit - tp
    fp = round(pasien_sehat * fpr)
    tn = pasien_sehat - fp

    # Teorema Bayes
    evidence_pos = (sensitivitas * prevalensi) + (fpr * (1 - prevalensi))
    posterior_bayes = (sensitivitas * prevalensi) / evidence_pos

    # Metrik Confusion Matrix
    accuracy = (tp + tn) / jumlah_pasien
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    npv = tn / (tn + fn)
    f1_score = 2 * (precision * recall) / (precision + recall)

    return {
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "sakit": pasien_sakit, "sehat": pasien_sehat,
        "evidence": evidence_pos, "bayes": posterior_bayes,
        "accuracy": accuracy, "precision": precision,
        "recall": recall, "specificity": specificity,
        "npv": npv, "f1": f1_score
    }


def tampilkan_hasil_skrining(label, data):
    print("-" * 48)
    print(f"HASIL SKRINING: {label}")
    print("-" * 48)
    print(f"{'Prediksi / Aktual':<20}{'Sakit':>8}{'Sehat':>8}{'Total':>10}")
    print(f"{'Positif (+)':<20}{data['tp']:>8}{data['fp']:>8}{data['tp']+data['fp']:>10}")
    print(f"{'Negatif (-)':<20}{data['fn']:>8}{data['tn']:>8}{data['fn']+data['tn']:>10}")
    print(f"{'Total':<20}{data['sakit']:>8}{data['sehat']:>8}{data['sakit']+data['sehat']:>10}")
    print()
    print(f"P(+) Evidence      : {data['evidence']:.4f} ({data['evidence']*100:.2f}%)")
    print(f"P(S|+) Bayes       : {data['bayes']:.4f} ({data['bayes']*100:.2f}%)")
    print(f"Accuracy           : {data['accuracy']*100:.2f}%")
    print(f"Precision          : {data['precision']*100:.2f}%")
    print(f"Recall             : {data['recall']*100:.2f}%")
    print(f"Specificity        : {data['specificity']*100:.2f}%")
    print(f"NPV                : {data['npv']*100:.2f}%")
    print(f"F1-Score           : {data['f1']*100:.2f}%")
    print()


def prediksi_naive_bayes(gejala_pasien):
    # Data rekam medis 200 pasien
    total_kelas = {"Tifus": 60, "Infeksi Virus": 140}
    frekuensi_ya = {
        "Tifus": {"Demam Sore-Malam": 48, "Lidah Kotor": 42, "Mual": 36},
        "Infeksi Virus": {"Demam Sore-Malam": 28, "Lidah Kotor": 14, "Mual": 70},
    }
    n_total = sum(total_kelas.values())
    skor_kelas = {}

    for nama_kelas, n_kelas in total_kelas.items():
        skor = n_kelas / n_total  # Prior P(Kelas)
        for gejala, bernilai_ya in gejala_pasien.items():
            p_ya = frekuensi_ya[nama_kelas][gejala] / n_kelas
            skor *= p_ya if bernilai_ya else (1 - p_ya)
        skor_kelas[nama_kelas] = skor

    total_evidence = sum(skor_kelas.values())
    posterior = {k: v / total_evidence for k, v in skor_kelas.items()}
    keputusan = max(posterior, key=posterior.get)
    return skor_kelas, total_evidence, posterior, keputusan


def tampilkan_diagnosis(nama_pasien, gejala):
    skor, evidence, post, hasil = prediksi_naive_bayes(gejala)
    teks_gejala = ", ".join(f"{k}={'Ya' if v else 'Tidak'}" for k, v in gejala.items())
    print("-" * 48)
    print(f"DIAGNOSIS NAIVE BAYES: {nama_pasien}")
    print(f"Gejala: {teks_gejala}")
    print("-" * 48)
    for k in skor:
        print(f"{k:<16} | Skor: {skor[k]:.4f} | Posterior: {post[k]*100:.2f}%")
    print(f"Evidence P(X)    : {evidence:.4f}")
    print(f"Keputusan AI     : {hasil}")
    print()


# Eksekusi Program
if __name__ == "__main__":
    klinik_umum = hitung_metrik_skrining(2000, 0.05, 0.90, 0.10)
    daerah_endemis = hitung_metrik_skrining(2000, 0.25, 0.90, 0.10)

    tampilkan_hasil_skrining("Klinik Umum (Prevalensi 5%)", klinik_umum)
    tampilkan_hasil_skrining("Daerah Endemis (Prevalensi 25%)", daerah_endemis)

    pasien_a = {"Demam Sore-Malam": True, "Lidah Kotor": False, "Mual": True}
    pasien_b = {"Demam Sore-Malam": True, "Lidah Kotor": True, "Mual": False}

    tampilkan_diagnosis("Pasien A", pasien_a)
    tampilkan_diagnosis("Pasien B", pasien_b)