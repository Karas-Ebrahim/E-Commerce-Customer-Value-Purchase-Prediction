"""Model Predictions: the existing validated Random Forest pipeline, shown with its real metrics and its limits.

Experimental. The model is not retrained here, only loaded and scored on the 52,008 modeling customers.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from dashboard import data, ui
from src import config, model_service

# Uncertainty results printed by the modeling notebook (section "Cross-Validation and Uncertainty",
# Random Forest row): bootstrap of the test set (300 resamples) and 5-fold CV on the training set.
NOTEBOOK_UNCERTAINTY = {
    "roc_auc_interval": (0.477, 0.594), "rmse_interval": (15.74, 23.95), "beats_mean_pct": 57.7,
    "cv_roc_auc": 0.5792, "cv_roc_auc_sd": 0.0303, "cv_r2": -0.0012,
}
SPLIT_LABEL = {"training": "Training (in-sample)", "test": "Test (out-of-sample)"}
PRED_LABEL = "Experimental expected spend, next 6 months (BRL)"


def render() -> None:
    ui.page_header("Model Predictions", "Expected merchandise spend of a customer over the next six months.",
                   tag="EXPERIMENTAL")
    try:
        bundle = data.model_bundle()
        df, scored = data.modeling_scored()
    except model_service.ModelArtifactError as exc:
        st.error(str(exc))
        return

    info = bundle.info
    rec = model_service.recorded_metrics(bundle)
    base = model_service.baseline_metrics(bundle)
    test_rec, train_rec = rec["test"], rec["train"]

    st.warning(
        f"**Predictive performance is weak.** On the held-out test customers the model explains almost none of the variation "
        f"(R² = {test_rec['R2']:.4f}) and its RMSE ({test_rec['RMSE']:.3f}) is practically the same as always predicting the "
        f"average ({base['Always mean']['Test RMSE']:.3f}). Its ability to rank buyers is barely above chance and not clearly "
        f"distinguishable from it (ROC-AUC {test_rec['ROC-AUC']:.3f}; 0.5 = random). Treat the output as an experimental, "
        "weak ranking signal, not as an estimate of what a customer will spend.")
    st.info(
        f"**Scope.** The model covers only the **{len(df):,} customers** with a delivered order before 2018-03-01 (the modeling "
        "dataset). Each prediction is the expected merchandise value (item price, freight excluded) the customer buys in the "
        "6 months after that date, in BRL. It is not a probability, and it is not defined for the other customers analysed "
        "elsewhere in this platform (for example the RFM customers).")

    buyers = scored.assign(buyer=scored["actual_future_spend"] > 0).groupby("split")["buyer"].agg(["size", "sum"])
    ui.kpi_row([
        {"label": "Modeling customers", "value": ui.integer(len(df)),
         "help": f"{ui.pct(100 * (scored['actual_future_spend'] > 0).mean())} bought in the 6-month window."},
        {"label": "Training customers", "value": ui.integer(buyers.loc["training", "size"]),
         "help": f"{buyers.loc['training', 'sum']} buyers. The model was fitted on these."},
        {"label": "Test customers", "value": ui.integer(buyers.loc["test", "size"]),
         "help": f"{buyers.loc['test', 'sum']} buyers. Never used for fitting or tuning."},
        {"label": "Model", "value": "Random Forest", "help": "100 trees, max depth 5, min 100 customers per leaf."},
    ])

    tab_eval, tab_pred, tab_lookup, tab_imp = st.tabs(
        ["Evaluation", "Predictions explorer", "Customer lookup", "Feature importance"])
    test = scored[scored["split"] == "test"]

    # ------------------------------------------------------------------ Evaluation
    with tab_eval:
        st.markdown("**Test-set metrics recorded by the modeling notebook** (`artifacts/models.json`)")
        ui.kpi_row([
            {"label": "RMSE", "value": f"{test_rec['RMSE']:.4f}",
             "help": f"Always-mean baseline: {base['Always mean']['Test RMSE']:.4f}; always-zero: {base['Always zero']['Test RMSE']:.4f}."},
            {"label": "R²", "value": f"{test_rec['R2']:.4f}", "help": "0 = no better than predicting the average."},
            {"label": "ROC-AUC", "value": f"{test_rec['ROC-AUC']:.4f}", "help": "Ability to rank buyers above non-buyers; 0.5 = random."},
            {"label": "PR-AUC", "value": f"{test_rec['PR-AUC']:.4f}",
             "help": f"A random ranking scores about {base['Always mean']['Test PR-AUC']:.4f} (the buyer share)."},
            {"label": "Top 10% capture", "value": f"{test_rec['Top 10% spend']:.1f}%",
             "help": f"Share of real spend found among the 10% of customers with the highest predictions "
                     f"({test_rec['Top 10% buyers']:.1f}% of buyers). Random ranking: 10%."},
        ])
        u = NOTEBOOK_UNCERTAINTY
        st.markdown(
            f"- **Not distinguishable from a constant guess on RMSE.** The test RMSE gap to the always-mean baseline is "
            f"{base['Always mean']['Test RMSE'] - test_rec['RMSE']:.4f}; the bootstrap 95% interval of the RMSE is about "
            f"{u['rmse_interval'][0]:.1f} to {u['rmse_interval'][1]:.1f}, and the model beats the baseline in "
            f"{u['beats_mean_pct']:.1f}% of resamples (50% would be a coin flip).\n"
            f"- **Weak ranking signal, not clearly better than chance.** Test ROC-AUC {test_rec['ROC-AUC']:.3f} has a 95% interval of "
            f"{u['roc_auc_interval'][0]:.3f} to {u['roc_auc_interval'][1]:.3f}, which contains 0.5. Cross-validation on the "
            f"training set gives {u['cv_roc_auc']:.3f} (sd {u['cv_roc_auc_sd']:.3f}) and R² {u['cv_r2']:.4f}.\n"
            f"- **Very few buyers.** Only {int(buyers.loc['test', 'sum'])} test customers bought, so every test metric is noisy.\n"
            "- Interval and cross-validation values are quoted from the notebook section *Cross-Validation and Uncertainty*.")

        comp = bundle.comparison.copy()
        comp.insert(1, "Selected", np.where(comp["Model"] == info["final_model"], "yes", ""))
        comp = comp.sort_values("RMSE")
        fig = go.Figure(go.Bar(x=comp["ROC-AUC"], y=comp["Model"], orientation="h",
                               marker_color=[ui.PALETTE["accent"] if m == info["final_model"] else ui.PALETTE["grey"] for m in comp["Model"]],
                               text=comp["ROC-AUC"].map(lambda v: f"{v:.3f}"), textposition="outside"))
        fig.add_vline(x=0.5, line_dash="dash", line_color=ui.PALETTE["alert"], annotation_text="random = 0.5")
        fig.update_layout(title="Test ROC-AUC of all models compared in the notebook (selected model highlighted)")
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(range=[0.45, 0.58])
        ui.show(ui.style_fig(fig, 360, legend=False), key="mdl_auc")
        st.dataframe(comp, hide_index=True, column_config={
            "MAE": st.column_config.NumberColumn(format="%.4f"), "RMSE": st.column_config.NumberColumn(format="%.4f"),
            "ROC-AUC": st.column_config.NumberColumn(format="%.4f"), "Train MAE": st.column_config.NumberColumn(format="%.4f"),
            "Test MSE": st.column_config.NumberColumn(format="%.3f"), "Train RMSE": st.column_config.NumberColumn(format="%.4f"),
            "Train R2": st.column_config.NumberColumn(format="%.4f"), "Test R2": st.column_config.NumberColumn(format="%.4f"),
            "Test PR-AUC": st.column_config.NumberColumn(format="%.4f"),
            "Top 10% spend": st.column_config.NumberColumn(format="%.2f"), "Top 10% buyers": st.column_config.NumberColumn(format="%.2f")})
        ui.note("MAE alone is misleading here: 98.9% of customers spend nothing, so 'always zero' has the lowest MAE without learning "
                "anything. That is why the notebook selects on RMSE, ranking quality and top-decile capture.")

        gains = model_service.gains_curve(test["actual_future_spend"], test["predicted_spend"])
        fig = go.Figure()
        for col, color, dash in [("Model (Random Forest)", ui.PALETTE["primary"], "solid"),
                                 ("Random ranking", ui.PALETTE["grey"], "dash"), ("Perfect ranking", "#222222", "dot")]:
            fig.add_scatter(x=gains["pct_customers"], y=gains[col], name=col, mode="lines", line=dict(color=color, dash=dash, width=2.5))
        fig.update_layout(title="Cumulative gains on the test customers")
        fig.update_xaxes(title_text="% of customers (highest prediction first)", ticksuffix="%")
        fig.update_yaxes(title_text="% of real spend found", ticksuffix="%")
        ui.show(ui.style_fig(fig, 380), key="mdl_gains")

        dec = model_service.decile_table(test["actual_future_spend"], test["predicted_spend"])
        st.markdown("**Test customers in 10 groups by predicted spend** (decile 1 = highest predictions)")
        st.dataframe(dec.drop(columns=["actual_spend"]), hide_index=True, column_config={
            "avg_predicted_spend": st.column_config.NumberColumn("Avg predicted (BRL)", format="%.2f"),
            "avg_actual_spend": st.column_config.NumberColumn("Avg actual (BRL)", format="%.2f"),
            "buyer_rate_pct": st.column_config.NumberColumn("Buyer rate %", format="%.2f"),
            "share_of_actual_spend_pct": st.column_config.NumberColumn("Share of real spend %", format="%.2f")})
        ui.note("A model with real skill would show actual spend falling steadily from decile 1 to decile 10. Here it does not, "
                "apart from a modest excess in decile 1.")

        with st.expander("Model integrity checks (computed live)"):
            for chk in model_service.integrity_checks(bundle, df, scored):
                st.markdown(f"{'✅' if chk['passed'] else '❌'} {chk['check']} - {chk['detail']}")
            st.caption(f"Pipeline: median imputation, log1p on skewed columns and RobustScaler fitted on the training customers, "
                       f"then a RandomForestRegressor. scikit-learn {info['scikit_learn_version']}, Python {info['python_version']}.")

    # ------------------------------------------------------------------ Explorer
    with tab_pred:
        choice = st.radio("Customers", ["All modeling customers", "Test customers (out-of-sample)",
                                        "Training customers (in-sample)"], horizontal=True, key="mdl_split")
        view = scored if choice.startswith("All") else scored[scored["split"] == ("test" if choice.startswith("Test") else "training")]
        if choice.startswith(("All", "Training")):
            st.caption("Training customers were used to fit the model, so their predictions are in-sample and can look better than "
                       "they would for new customers. Judge the model on the test customers only.")
        fig = go.Figure()
        for sp, color in [("training", ui.PALETTE["grey"]), ("test", ui.PALETTE["primary"])]:
            part = view[view["split"] == sp]
            if len(part):
                fig.add_histogram(x=part["predicted_spend"], name=SPLIT_LABEL[sp], histnorm="percent", marker_color=color,
                                  opacity=0.75, xbins=dict(size=0.25))
        fig.update_layout(barmode="overlay", title="Distribution of predicted spend (% of customers in each group)")
        fig.update_xaxes(title_text=PRED_LABEL)
        fig.update_yaxes(ticksuffix="%")
        ui.show(ui.style_fig(fig, 340), key="mdl_hist")

        summary = view.groupby("split").agg(
            customers=("predicted_spend", "size"), mean_predicted=("predicted_spend", "mean"),
            median_predicted=("predicted_spend", "median"), mean_actual=("actual_future_spend", "mean"),
            buyers=("actual_future_spend", lambda s: int((s > 0).sum()))).reset_index()
        summary["split"] = summary["split"].map(SPLIT_LABEL)
        st.dataframe(summary, hide_index=True, column_config={
            "split": "Group", "customers": st.column_config.NumberColumn("Customers", format="%d"),
            "mean_predicted": st.column_config.NumberColumn("Mean predicted (BRL)", format="%.3f"),
            "median_predicted": st.column_config.NumberColumn("Median predicted (BRL)", format="%.3f"),
            "mean_actual": st.column_config.NumberColumn("Mean actual spend (BRL)", format="%.3f"),
            "buyers": st.column_config.NumberColumn("Buyers", format="%d")})

        lo, hi = float(view["predicted_spend"].min()), float(view["predicted_spend"].max())
        rng = st.slider(f"Predicted spend range ({PRED_LABEL})", lo, hi, (lo, hi), step=0.01, key="mdl_range")
        sel = view[view["predicted_spend"].between(*rng)].sort_values("predicted_spend", ascending=False)
        out = sel.assign(group=sel["split"].map(SPLIT_LABEL))[[config.ID_COL, "group", "predicted_spend", "actual_future_spend"]]
        st.caption(f"{len(out):,} customers in the selection (top 500 shown).")
        st.dataframe(out.head(500), hide_index=True, column_config={
            "group": "Group", "predicted_spend": st.column_config.NumberColumn("Predicted spend (BRL, experimental)", format="%.3f"),
            "actual_future_spend": st.column_config.NumberColumn("Actual spend in window (BRL)", format="%.2f")})
        st.download_button("Download selection as CSV", out.to_csv(index=False).encode("utf-8"),
                           file_name="model_predictions_selection.csv", mime="text/csv", key="mdl_dl")

    # ------------------------------------------------------------------ Lookup
    with tab_lookup:
        top = scored.sort_values("predicted_spend", ascending=False).head(25)
        quick = st.selectbox("Quick pick: the 25 highest predictions", top[config.ID_COL].tolist(),
                             format_func=lambda c: f"{c[:12]}...  ({SPLIT_LABEL[top.set_index(config.ID_COL).loc[c, 'split']]})",
                             key="mdl_quick")
        typed = st.text_input("...or enter a customer_unique_id", key="mdl_typed", placeholder="paste a customer_unique_id").strip()
        cid = typed or quick
        row = scored[scored[config.ID_COL] == cid]
        if row.empty:
            st.warning("This customer is not in the modeling dataset (the model only covers customers with a delivered "
                       "order before 2018-03-01).")
        else:
            r = row.iloc[0]
            ui.kpi_row([
                {"label": "Predicted spend (experimental)", "value": ui.brl(r["predicted_spend"]),
                 "help": "Expected merchandise value over the 6 months after 2018-03-01."},
                {"label": "Actual spend in that window", "value": ui.brl(r["actual_future_spend"])},
                {"label": "Group", "value": SPLIT_LABEL[r["split"]]},
            ])
            if r["split"] == "training":
                st.caption("This customer was part of the training data, so the prediction is in-sample.")
            if r["actual_future_spend"] == 0:
                st.caption("Most customers (98.9%) buy nothing in the window; the model predicts small positive averages for everyone.")
            feats = ["historical_order_count", "recency_days", "historical_total_merchandise_value", "historical_avg_order_value",
                     "historical_review_count", "historical_avg_review_score"]
            vals = df[df[config.ID_COL] == cid].iloc[0][feats]
            st.dataframe(vals.rename("value").reset_index().rename(columns={"index": "feature"}), hide_index=True)

    # ------------------------------------------------------------------ Importance
    with tab_imp:
        imp = model_service.feature_importances(bundle).head(15)
        fig = go.Figure(go.Bar(x=imp["importance"].iloc[::-1], y=imp["feature"].iloc[::-1], orientation="h",
                               marker_color=[ui.PALETTE["grey"] if b else ui.PALETTE["primary"] for b in imp["is_binary_code_bit"].iloc[::-1]],
                               text=imp["importance"].iloc[::-1].map(lambda v: f"{v:.3f}"), textposition="outside"))
        fig.update_layout(title="Random Forest: top 15 feature importances (grey = single bit of a binary code)")
        fig.update_xaxes(range=[0, float(imp["importance"].max()) * 1.2])
        ui.show(ui.style_fig(fig, 520, legend=False), key="mdl_imp")
        ui.note("Importance is spread almost evenly: no single feature dominates, which is what a weak signal looks like. Importance "
                "describes what the trees split on, not what causes spending. State and category are stored as binary codes, "
                "so a single bit has no meaning on its own.")
