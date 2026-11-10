"""Experiment-level features of every treatment experiment (analysis plan v10,
section 2.3, G8), fixed before the gene-level model is fitted.

  treatment class   causal  -- restores the causal gene or its dosage:
                               gene therapy, transgene excision or
                               reactivation, ASO dosage normalisation,
                               gene or chromosome silencing, base editing,
                               copy-number restoration, CRISPRa
                    pharmacological -- a drug or biologic
                    other   -- environmental, dietary, or a genetic
                               manipulation of something other than the
                               causal gene
  disease group     autism-associated when the causal gene is a SFARI Gene
                    gene, the CNV an autism CNV (dup15q, 16p11.2, 22q11.2)
                    or the model an autism model (BTBR, VPA, MIA); other
                    NDD otherwise (Down syndrome, fetal alcohol)
  partial           dosage normalisation of one gene of a multi-gene lesion
                    (single chromosome-21 genes in Down syndrome)
  confounded        single isogenic or patient lines, or a group processed
                    apart (version-9 dagger)
"""
from __future__ import annotations

CAUSAL = {"rtt_aav_cx", "rtt_aav_hip", "dup_rescue", "dup_aso4", "dup_aso8",
          "dup_aso", "dravet_cx", "dravet_hip", "cdkl5_abe1", "cdkl5_abe2",
          "rtt_t158m_e2ko", "sgs_aso30", "sgs_aso50", "kmt2a_rescue",
          "ds_xist_npc", "ds_bach1_aso", "ds_pknox1_aso", "ds_brwd1_f",
          "ds_brwd1_m", "satb2_aav", "foxg1_crispra"}
OTHER = {"vpa_notch", "fasd_enrich", "ds_choline_bfcn", "ds_choline_msn1",
         "ds_choline_msn3"}
PARTIAL = {"ds_bach1_aso", "ds_pknox1_aso", "ds_brwd1_f", "ds_brwd1_m"}
OTHER_NDD = {"ds_lam_cx", "ds_lam_hip", "ds_saha", "ds_tofa_hip", "ds_tofa_cx",
             "ds_xist_npc", "ds_bach1_aso", "ds_pknox1_aso", "ds_choline_bfcn",
             "ds_choline_msn1", "ds_choline_msn3", "ds_brwd1_f", "ds_brwd1_m",
             "fasd_enrich"}
CONFOUNDED = {"rtt_t158m_e2ko", "cdkl5_abe1", "cdkl5_abe2", "tsc2_eft508",
              "tsc1_rapa", "kdm5c_wnt16", "kdm5c_wnt32", "btbr_asiv",
              "ds_xist_npc", "ds_bach1_aso", "ds_pknox1_aso",
              "depdc5_rapa_diff", "depdc5_rapa_npc", "foxg1_crispra"}
IN_VITRO = {"rtt_t158m_e2ko", "cdkl5_abe1", "cdkl5_abe2", "tsc2_eft508",
            "rtt_trehalose",
            "tsc1_rapa", "kdm5c_wnt16", "kdm5c_wnt32", "sgs_aso30",
            "sgs_aso50", "kmt2a_rescue", "ds_xist_npc", "ds_bach1_aso",
            "ds_pknox1_aso", "depdc5_rapa_diff", "depdc5_rapa_npc",
            "satb2_aav", "foxg1_crispra"}
# not neurodevelopmental: spinal muscular atrophy references and the
# topotecan negative control stay out of the primary model (plan 3.5)
EXCLUDED_FROM_MODEL = {"sma_nusinersen", "sma_ms023", "sma_cdna", "sma_hiti",
                       "sma_harmine", "top1_topotecan"}


def tissue_class(tissue: str, key: str) -> str:
    t = (tissue or "").lower()
    if key in IN_VITRO:
        return "neural_cells"
    if "hippocamp" in t:
        return "hippocampus"
    if "cerebell" in t:
        return "cerebellum"
    if "cortex" in t or "pfc" in t or "prefrontal" in t:
        return "cortex"
    return "other_brain"


def features(study) -> dict:
    k = study.key
    return dict(
        treatment_class=("causal" if k in CAUSAL else
                         "other" if k in OTHER else "pharmacological"),
        disease_group="other_ndd" if k in OTHER_NDD else "autism_associated",
        partial=k in PARTIAL, confounded=k in CONFOUNDED,
        in_vitro=k in IN_VITRO, species=study.species,
        tissue_class=tissue_class(study.tissue or study.system, k))
