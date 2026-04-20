"""
Lancement séquentiel de toutes les expériences.

Utilisation :
    cd language-identification-project
    python src/experiments/run_all.py              # toutes les expériences
    python src/experiments/run_all.py --exp 1 2 4  # expériences sélectionnées
    python src/experiments/run_all.py --skip 3 5   # sauter les longues expériences

Ordre recommandé :
    Exp 1 → Exp 2 → Exp 4 → Exp 3 → Exp 5
    (1 et 2 utilisent le même modèle pré-entraîné, pas de GPU requis après le chargement)
    (3 et 5 nécessitent un réentraînement — préférez Colab pour ceux-ci)
"""

import os
import sys
import json
import argparse
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))

# ---------------------------------------------------------------------------
# Registre des expériences
# ---------------------------------------------------------------------------

EXPERIMENTS = {
    1: {
        "name":   "Baseline propre — mBERT WiLI (langues communes), test tronqué à 100 chars",
        "module": "experiments.experiment_1",
        "heavy":  False,
        "requires_model": True,
    },
    2: {
        "name":   "Robustesse au bruit — insertion, suppression, permutation (WiLI langues communes)",
        "module": "experiments.experiment_2",
        "heavy":  False,
        "requires_model": True,
    },
    3: {
        "name":   "Low-resource (AfriSenti) — nombre de langues, exemples et longueur",
        "module": "experiments.experiment_3",
        "heavy":  True,   # réentraîne plusieurs modèles
        "requires_model": False,
    },
    4: {
        "name":   "Cross-domain — mBERT WiLI évalué sur tweets AfriSenti (langues communes)",
        "module": "experiments.experiment_4",
        "heavy":  False,
        "requires_model": True,
    },
    5: {
        "name":   "In-domain social — entraînement et évaluation sur AfriSenti (langues communes)",
        "module": "experiments.experiment_5",
        "heavy":  True,   # réentraîne un modèle
        "requires_model": False,
    },
}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_experiment(exp_id: int):
    """Importe et exécute une expérience par son identifiant."""
    import importlib
    info = EXPERIMENTS[exp_id]
    print(f"\n{'#'*60}")
    print(f"# Expérience {exp_id} — {info['name']}")
    print(f"{'#'*60}\n")

    t0 = time.time()
    try:
        mod     = importlib.import_module(info["module"])
        results = mod.run()
        elapsed = time.time() - t0
        print(f"\n[OK] Expérience {exp_id} terminée en {elapsed/60:.1f} min.")
        return {"status": "ok", "elapsed_min": elapsed / 60, "results": results}
    except Exception as e:
        elapsed = time.time() - t0
        print(f"\n[ERREUR] Expérience {exp_id} échouée après {elapsed:.0f}s : {e}")
        import traceback
        traceback.print_exc()
        return {"status": "error", "error": str(e), "elapsed_min": elapsed / 60}


def main():
    parser = argparse.ArgumentParser(
        description="Lance une ou plusieurs expériences NLP.")
    parser.add_argument("--exp",  type=int, nargs="+",
                        help="Identifiants des expériences à lancer (ex: --exp 1 2 4)")
    parser.add_argument("--skip", type=int, nargs="+",
                        help="Identifiants des expériences à ignorer (ex: --skip 3 5)")
    args = parser.parse_args()

    # Sélection des expériences à lancer
    if args.exp:
        to_run = sorted(set(args.exp) & set(EXPERIMENTS))
    else:
        to_run = sorted(EXPERIMENTS)

    if args.skip:
        to_run = [e for e in to_run if e not in args.skip]

    print("=" * 60)
    print("  Pipeline expérimental — Identification de la langue")
    print("  Langues communes WiLI ∩ AfriSenti")
    print("=" * 60)
    print(f"\nExpériences sélectionnées : {to_run}")
    heavy = [e for e in to_run if EXPERIMENTS[e]["heavy"]]
    need_model = [e for e in to_run if EXPERIMENTS[e].get("requires_model")]
    if heavy:
        print(f"[INFO] Expériences lourdes (réentraînement) : {heavy}")
    if need_model:
        print(f"[INFO] Expériences nécessitant models/mbert_wili_common/ : {need_model}")
        if not os.path.isdir("models/mbert_wili_common"):
            print("[WARN] models/mbert_wili_common/ introuvable — lancer train_cluster.py d'abord.")

    # Boucle principale
    summary = {}
    total_start = time.time()

    for exp_id in to_run:
        result = run_experiment(exp_id)
        summary[exp_id] = result

    total_elapsed = time.time() - total_start

    # Résumé final
    print("\n" + "=" * 60)
    print("  RÉSUMÉ")
    print("=" * 60)
    for exp_id, res in summary.items():
        status  = res["status"]
        elapsed = res["elapsed_min"]
        icon    = "✓" if status == "ok" else "✗"
        print(f"  {icon} Exp {exp_id} : {status}  ({elapsed:.1f} min)")

    print(f"\nDurée totale : {total_elapsed/60:.1f} min")

    # Sauvegarde du résumé global
    summary_path = os.path.join("outputs", "experiments", "summary.json")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w") as f:
        # Filtrer les valeurs non-sérialisables dans results
        clean = {str(k): {"status": v["status"], "elapsed_min": v["elapsed_min"]}
                 for k, v in summary.items()}
        json.dump(clean, f, indent=2)
    print(f"Résumé sauvegardé : {summary_path}")


if __name__ == "__main__":
    main()
