"""California Housing․ տների մեդիանային արժեքի կանխատեսում OLS-ով (LinearRegression)։

Տեղադրում՝ python -m pip install numpy pandas matplotlib scikit-learn threadpoolctl
Գործարկում՝ python housing_linear_regression.py
Առանց թյունինգի (արագ)՝ python housing_linear_regression.py --no-tune

Բարելավումներ՝
  1) թիրախի լոգարիթմ (TransformedTargetRegressor),
  2) n_clusters և gamma պարամետրերի GridSearchCV թյունինգ,
  3) 5-fold cross-validation ուսուցման տվյալների վրա,
Մոդելը մնում է սովորական գծային ռեգրեսիա՝ առանց ռեգուլյարացիայի։
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import TransformedTargetRegressor
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

TARGET = "MedHouseVal"
RANDOM_STATE = 42
CAP_USD = 500_001  # տվյալների բազայում գները կտրված են այս արժեքում
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "housing_results"


def clean_housing(raw):
    """Մաքրել բացակայող արժեքներով և ամբողջությամբ կրկնվող տողերը։"""
    without_missing = raw.dropna()
    # Կրկնությունը ստուգել բոլոր սյունակներով, ներառյալ թիրախային գինը։
    cleaned = without_missing.drop_duplicates()
    counts = {
        "input_rows": len(raw),
        "dropped_missing_rows": len(raw) - len(without_missing),
        "dropped_duplicate_rows": len(without_missing) - len(cleaned),
        "clean_rows": len(cleaned),
        "capped_rows": int(cleaned[TARGET].ge(CAP_USD).sum()),
    }
    return cleaned, counts


class HousingFeatures(TransformerMixin, BaseEstimator):
    """Բոլոր սովորող մշակումները fit են արվում տվյալ fold-ի train-ի վրա։

    Մոդելը գծային է ընդլայնված հատկանիշների գործակիցների նկատմամբ։
    Աշխարհագրական հեռավորությունը մոտավոր է՝ լայնության ուղղումով։
    """

    def __init__(self, n_clusters=150, gamma=20.0):
        self.n_clusters = n_clusters
        self.gamma = gamma

    @staticmethod
    def _geo(X):
        return np.column_stack([
            X["Latitude"],
            X["Longitude"] * np.cos(np.deg2rad(37.0)),
        ])

    @staticmethod
    def _base(X):
        log_columns = ["MedInc", "AveRooms", "AveOccup", "Population"]
        logged = np.log1p(X[log_columns].clip(lower=0)).add_prefix("log1p_")
        # Ննջասենյակների տվյալը մոդելին փոխանցել միայն նրանց մասնաբաժնով։
        bedroom_ratio = X["AveBedrms"] / np.maximum(X["AveRooms"], 1e-6)
        # Population / AveOccup = տնային տնտեսությունների մոտավոր քանակ։
        households = X["Population"] / np.maximum(X["AveOccup"], 1e-6)
        base = pd.concat([X.drop(columns="AveBedrms"), logged], axis=1)
        return base.assign(BedRatio=bedroom_ratio, Households=households)

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        base_frame = self._base(X)
        self.base_feature_names_ = base_frame.columns.to_numpy()
        base = base_frame.to_numpy(dtype=float)
        # Ծայրահեղ մուտքային արժեքները սահմանափակվում են train-ի քվանտիլներով։
        self.lower_ = np.quantile(base, 0.005, axis=0)
        self.upper_ = np.quantile(base, 0.995, axis=0)
        clipped = np.clip(base, self.lower_, self.upper_)
        self.base_scaler_ = StandardScaler().fit(clipped)
        scaled = self.base_scaler_.transform(clipped)
        self.poly_ = PolynomialFeatures(
            degree=2, include_bias=False
        ).fit(scaled)
        self.kmeans_ = KMeans(
            n_clusters=self.n_clusters, n_init=1,
            random_state=RANDOM_STATE
        ).fit(self._geo(X))
        return self

    def transform(self, X):
        check_is_fitted(self, ["kmeans_", "poly_", "base_scaler_"])
        if list(X.columns) != list(self.feature_names_in_):
            raise ValueError("Հատկանիշների անուններն ու հերթականությունը փոխվել են։")
        base = np.clip(self._base(X).to_numpy(dtype=float), self.lower_, self.upper_)
        scaled = self.base_scaler_.transform(base)
        polynomial = self.poly_.transform(scaled)
        # Յուրաքանչյուր կենտրոնի նմանությունը սահուն նվազում է հեռավորության հետ։
        similarity = rbf_kernel(
            self._geo(X), self.kmeans_.cluster_centers_, gamma=self.gamma
        )
        income_interaction = similarity * X["MedInc"].to_numpy()[:, None]
        return np.column_stack([
            polynomial, similarity, income_interaction
        ])

    def get_feature_names_out(self, input_features=None):
        """Անունները նույն հերթականությամբ են, ինչ transform-ի սյունակները։"""
        check_is_fitted(self, ["poly_", "kmeans_"])
        if input_features is not None and list(input_features) != list(self.feature_names_in_):
            raise ValueError("Հատկանիշների անունները չեն համապատասխանում։")
        poly_names = self.poly_.get_feature_names_out(
            [f"z_{name}" for name in self.base_feature_names_]
        )
        geo_names = [f"geo_sim_{i:03d}" for i in range(self.n_clusters)]
        income_names = [f"{name} * MedInc" for name in geo_names]
        return np.asarray([*poly_names, *geo_names, *income_names], dtype=object)


def build_model(use_log=True):
    """Հատկանիշների ընդլայնում + սովորական գծային ռեգրեսիա (ըստ ցանկության՝ log թիրախով)։"""
    pipeline = Pipeline([
        ("features", HousingFeatures()),
        ("scale", StandardScaler()),
        ("regression", LinearRegression()),
    ])
    # Սովորում է log(գին)-ի վրա, կանխատեսումները ավտոմատ վերադարձնում է դոլարի։
    if use_log:
        return TransformedTargetRegressor(
            regressor=pipeline, func=np.log1p, inverse_func=np.expm1
        )
    # func=None → նույնական տրանսֆորմացիա (թիրախը մնում է դոլարով)
    return TransformedTargetRegressor(regressor=pipeline)


def evaluate(y_true, pred):
    return {
        "R2": float(r2_score(y_true, pred)),
        "MAE_USD": float(mean_absolute_error(y_true, pred)),
        "RMSE_USD": float(np.sqrt(mean_squared_error(y_true, pred))),
    }


def save_plots(X_train, y_train, y_test, pred, model, output_dir, show_plots):
    """Պահպանել գների, սխալների, կոռելացիաների և գործակիցների գրաֆիկները։"""

    def save_figure(fig, filename):
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=180, bbox_inches="tight")
        if not show_plots:
            plt.close(fig)

    corr = X_train.assign(**{TARGET: y_train}).corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=65, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="Pearson correlation")
    ax.set_title("Correlations: original features in training data")
    save_figure(fig, "correlation_heatmap.png")

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, pred, s=8, alpha=0.25, label="Test predictions")
    limits = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
    ax.plot(limits, limits, "r--", label="Perfect prediction: y = x")
    ax.set(xlabel="Actual price (USD)", ylabel="Predicted price (USD)",
           title=f"Actual vs predicted prices | Test R2 = {r2_score(y_test, pred):.4f}")
    ax.legend()
    ax.grid(alpha=0.25)
    save_figure(fig, "actual_vs_predicted.png")

    residuals = np.asarray(y_test) - pred
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(residuals, bins=60, color="purple", alpha=0.75, edgecolor="white")
    ax.axvline(0, color="red", linestyle="--", label="Zero error")
    ax.axvline(residuals.mean(), color="black", linestyle=":",
               label=f"Mean error: {residuals.mean():,.0f} USD")
    ax.set(xlabel="Actual - predicted (USD)", ylabel="Count",
           title="Test residual distribution")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    save_figure(fig, "residual_distribution.png")

    # TransformedTargetRegressor-ի ներսում fit արված pipeline-ը՝ regressor_
    fitted_pipeline = model.regressor_
    names = fitted_pipeline.named_steps["features"].get_feature_names_out()
    coefficients = fitted_pipeline.named_steps["regression"].coef_
    if len(names) != len(coefficients):
        raise ValueError("Հատկանիշների և գործակիցների քանակները չեն համապատասխանում։")
    coef_table = pd.DataFrame({
        "Feature": names,
        "Standardized_coefficient": coefficients,
        "Absolute_coefficient": np.abs(coefficients),
    }).sort_values("Absolute_coefficient", ascending=False)
    coef_table.to_csv(output_dir / "standardized_coefficients.csv", index=False)
    top = coef_table.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = np.where(top["Standardized_coefficient"] >= 0, "seagreen", "indianred")
    ax.barh(top["Feature"], top["Standardized_coefficient"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(xlabel="OLS coefficient per 1 SD (effect on log1p(price))",
           title="Top 15 standardized coefficients")
    ax.legend(handles=[Patch(color="seagreen", label="Positive coefficient"),
                       Patch(color="indianred", label="Negative coefficient")])
    ax.grid(axis="x", alpha=0.25)
    save_figure(fig, "top_standardized_coefficients.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(pred, residuals, s=8, alpha=0.25)
    ax.axhline(0, color="red", linestyle="--")
    ax.set(xlabel="Predicted price (USD)",
           ylabel="Actual - predicted (USD)", title="Test residuals vs prediction")
    ax.grid(alpha=0.25)
    save_figure(fig, "residuals_vs_prediction.png")

    print("\nԳրաֆիկները պահպանված են:")
    for filename in ["actual_vs_predicted.png", "residual_distribution.png",
                     "correlation_heatmap.png", "top_standardized_coefficients.png",
                     "residuals_vs_prediction.png"]:
        print(" -", filename)
    if show_plots:
        plt.show()
        plt.close("all")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--show-plots", action="store_true")
    parser.add_argument("--no-tune", action="store_true",
                        help="բաց թողնել GridSearchCV-ն (օգտագործել n_clusters=150, gamma=20)")
    parser.add_argument("--no-log", action="store_true",
                        help="չօգտագործել թիրախի լոգարիթմը")
    args = parser.parse_args()
    use_log = not args.no_log

    housing = fetch_california_housing(as_frame=True)
    raw = housing.frame.copy()
    # MedHouseVal-ը տրված է 100,000 ԱՄՆ դոլարի միավորներով։
    raw[TARGET] = (raw[TARGET] * 100_000).round(2)
    data, counts = clean_housing(raw)
    X = data[housing.feature_names]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    # Բոլոր տողերը, ներառյալ 500001-ով կտրվածները, մնում են ուսուցման մեջ։
    X_fit, y_fit = X_train, y_train

    model = build_model(use_log)
    with threadpool_limits(limits=4):
        if args.no_tune:
            model.fit(X_fit, y_fit)
            best_params = {"n_clusters": 150, "gamma": 20.0}
        else:
            grid = GridSearchCV(
                build_model(use_log),
                {"regressor__features__n_clusters": [80, 150, 250],
                 "regressor__features__gamma": [10, 20, 40]},
                cv=3, scoring="neg_root_mean_squared_error", n_jobs=1,
            )
            grid.fit(X_fit, y_fit)
            model = grid.best_estimator_  # արդեն refit է արված ամբողջ X_fit-ի վրա
            best_params = grid.best_params_
            print(f"Լավագույն պարամետրեր՝ {best_params}")

        # 5-fold CV ուսուցման տվյալների վրա (թեստային տվյալները չեն օգտագործվում)
        cv_r2 = cross_val_score(model, X_fit, y_fit, cv=5, scoring="r2", n_jobs=1)
        predictions = model.predict(X_test)

    scores = evaluate(y_test, predictions)

    print(f"Կարգավորում՝ log թիրախ={use_log}")
    print(f"Սկզբնական հատկանիշներ ({X.shape[1]})՝ {', '.join(X.columns)}")
    print(f"Տողեր սկզբում՝ {counts['input_rows']:,}")
    print(f"Հեռացված թերի տողեր՝ {counts['dropped_missing_rows']:,}")
    print(f"Հեռացված կրկնություններ՝ {counts['dropped_duplicate_rows']:,}")
    print(f"Մաքրումից հետո՝ {counts['clean_rows']:,}")
    print(f"Կտրված ({CAP_USD:,} USD) գրառումներ՝ {counts['capped_rows']:,}")
    print(f"Ուսուցման տողեր՝ {len(X_fit):,}, "
          f"թեստային տողեր՝ {len(X_test):,}")
    print(f"CV R² (5-fold, train) = {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")
    print(f"Թեստ R² = {scores['R2']:.4f}, MAE = {scores['MAE_USD']:,.0f}, "
          f"RMSE = {scores['RMSE_USD']:,.0f} USD")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"subset": "test", **scores},
        {"subset": "cv5_train_mean_R2", "R2": float(cv_r2.mean()),
         "MAE_USD": np.nan, "RMSE_USD": np.nan},
    ]).to_csv(args.output_dir / "test_metrics.csv", index=False)
    pd.DataFrame({
        "row_index": X_test.index,
        "actual_usd": y_test.to_numpy(),
        "predicted_usd": predictions,
    }).to_csv(args.output_dir / "test_predictions.csv", index=False)
    save_plots(X_fit, y_fit, y_test, predictions, model, args.output_dir, args.show_plots)
    print(f"Արդյունքների պանակ՝ {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
