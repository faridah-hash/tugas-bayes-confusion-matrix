"""Verifikasi Kasus 1 (Confusion Matrix & Bayes) dan Kasus 2 (Naive Bayes) - tanpa library ML."""

N = 2000


def kasus1(nama, prior, sens, fpr):
    S = N * prior
    H = N - S
    TP = sens * S
    FN = S - TP
    FP = fpr * H
    TN = H - FP

    p_pos = sens * prior + fpr * (1 - prior)          # P(+) total probabilitas
    p_s_pos = sens * prior / p_pos                    # Teorema Bayes

    acc = (TP + TN) / N
    prec = TP / (TP + FP)
    rec = TP / (TP + FN)
    spec = TN / (TN + FP)
    npv = TN / (TN + FN)
    f1 = 2 * prec * rec / (prec + rec)

    print(f"=== {nama} (Prior = {prior:.0%}) ===")
    print(f"Pasien sakit = {S:.0f}, sehat = {H:.0f}")
    print(f"TP={TP:.0f}  FN={FN:.0f}  FP={FP:.0f}  TN={TN:.0f}")
    print(f"P(+)     = {p_pos:.4f}")
    print(f"P(S|+)   = {p_s_pos:.4f} ({p_s_pos:.2%})")
    print(f"Accuracy = {acc:.4f}")
    print(f"Precision= {prec:.4f}")
    print(f"Recall   = {rec:.4f}")
    print(f"Specific.= {spec:.4f}")
    print(f"NPV      = {npv:.4f}")
    print(f"F1-Score = {f1:.4f}\n")


# ---------------- Kasus 2 ----------------
n_T, n_V = 60, 140
n_total = n_T + n_V
prior = {"Tifus": n_T / n_total, "Infeksi Virus": n_V / n_total}

# jumlah pasien yang "Ya" per gejala
ya = {
    "Tifus": {"demam": 48, "lidah": 42, "mual": 36},
    "Infeksi Virus": {"demam": 28, "lidah": 14, "mual": 70},
}
n_kelas = {"Tifus": n_T, "Infeksi Virus": n_V}


def likelihood(kelas, gejala, nilai_ya):
    p_ya = ya[kelas][gejala] / n_kelas[kelas]
    return p_ya if nilai_ya else 1 - p_ya      # aturan komplemen


def naive_bayes(nama, x):
    skor = {}
    for k in prior:
        s = prior[k]
        for g, v in x.items():
            s *= likelihood(k, g, v)
        skor[k] = s
    evidence = sum(skor.values())
    post = {k: skor[k] / evidence for k in skor}
    keputusan = max(post, key=post.get)
    print(f"=== {nama}: {x} ===")
    for k in skor:
        print(f"Skor {k:14s} = {skor[k]:.4f} | Posterior = {post[k]:.4f} ({post[k]:.2%})")
    print(f"Evidence P(X) = {evidence:.4f}")
    print(f"KEPUTUSAN AI  : {keputusan}\n")


if __name__ == "__main__":
    kasus1("Klinik Umum", 0.05, 0.90, 0.10)
    kasus1("Puskesmas Daerah Endemis", 0.25, 0.90, 0.10)
    print("Prior:", prior, "\n")
    naive_bayes("Pasien A", {"demam": True, "lidah": False, "mual": True})
    naive_bayes("Pasien B", {"demam": True, "lidah": True, "mual": False})
