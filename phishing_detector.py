"""
phishing_detector.py
====================
Phishing Email Detection using Scikit-learn.

Pipeline:
  1. Load / generate dataset
  2. Feature extraction  (URLs, keywords, punctuation, length, etc.)
  3. Train Random Forest + Logistic Regression
  4. Evaluate with accuracy, classification report, confusion matrix
  5. Live prediction demo
"""

import re
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for file saving
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# 1.  DATASET
# ─────────────────────────────────────────────────────────────

PHISHING_EMAILS = [
    ("URGENT: Your account has been suspended! Click http://paypa1-secure.xyz/login to verify NOW or lose access forever!", 1),
    ("Dear valued customer, confirm your banking details at http://secure-bank-update.ru/verify?id=8821 immediately", 1),
    ("You have WON $1,000,000! Claim prize at http://lottery-winner-claim.biz/prize?token=abc123 Enter credit card", 1),
    ("ALERT: Suspicious login detected. Reset password: http://amaz0n-security.net/reset?user=you&key=xyz", 1),
    ("Your PayPal account is limited. Resolve: http://paypal-resolution-center.tk/case?id=11203", 1),
    ("Free iPhone 15 giveaway! Limited time! http://apple-giveaway-2024.xyz/claim Enter SSN to verify identity", 1),
    ("IRS TAX REFUND PENDING. Provide bank info at http://irs-refund-portal.cc/claim?ref=7712 or refund cancelled", 1),
    ("Your Netflix subscription expired. Update billing at http://netflix-billing-update.ml/renew?acct=you", 1),
    ("Congratulations! You are selected for $500 gift card. http://walmart-gift-winner.tk/redeem SSN required", 1),
    ("Microsoft Security Alert: Virus detected on your PC! Call +1-800-SCAM-NOW or visit http://ms-support-fix.xyz", 1),
    ("Dear user, your email storage is FULL. Upgrade FREE: http://gmail-storage-free.biz/upgrade?mail=you@mail.com", 1),
    ("Bank of America: Unusual activity on acct ****4821. Verify http://bofa-secure-alert.ru/verify?acct=4821", 1),
    ("FedEx package held! Pay $2.99 customs fee: http://fedex-customs-fee.xyz/pay?track=87261 or package returned", 1),
    ("Your crypto wallet needs verification. Login: http://coinbase-verify-now.biz/wallet?id=crypto123 URGENT", 1),
    ("WINNER NOTICE: lottery draw #8821. Claim $2.5M at http://uk-lottery-claim.cc/prize Enter bank details now", 1),
    ("Chase Bank: Account locked due to suspicious activity. Unlock: http://chase-unlock-account.net/login?ref=7712", 1),
    ("Dear customer, update KYC immediately or account closed: http://hdfc-kyc-update.xyz/verify?cust=id901", 1),
    ("Amazon order PROBLEM! Your package returned. Reorder: http://amaz0n-order-help.tk/reorder?ord=221B", 1),
    ("Social Security Number suspended! Avoid arrest: call 1-800-SSA-SCAM or http://ssa-alert-portal.biz/case", 1),
    ("DHL: Parcel delayed customs duty unpaid $3.50: http://dhl-customs-clearance.xyz/pay?parcel=DHL8821", 1),
    ("Your iCloud account hacked! Verify identity: http://apple-id-verify.tk/secure?apple_id=you@mail.com URGENT", 1),
    ("Exclusive deal: 90% off everything! Shop: http://online-deals-exclusive.biz/shop?promo=WIN Enter card details", 1),
    ("Password expires TODAY. Update now: http://company-portal-secure.xyz/password-reset?user=employee&exp=today", 1),
    ("Zoom meeting invitation from CEO. Join: http://zoom-meeting-secure.tk/join?meeting=ceo-private&pwd=1234", 1),
    ("Tax season offer: maximize refund! Submit details: http://taxrefund-maximize.biz/submit?ssn=required", 1),
    ("Your WhatsApp account will be deleted! Verify: http://whatsapp-verify-account.xyz/verify?phone=+1xxx", 1),
    ("STUDENT LOAN FORGIVENESS APPROVED. Claim: http://loan-forgiveness-portal.biz/claim?ssn=required EXPIRES TODAY", 1),
    ("HR: salary revision document http://company-hr-portal.xyz/salary?emp=you&token=abc Please login immediately", 1),
    ("Antivirus expired! Your PC at risk. Renew FREE: http://antivirus-free-renew.tk/renew?license=expired", 1),
    ("Romance scam: I am princess, need $500 wire transfer to unlock $5M inheritance. Email me back dear friend", 1),
    ("FINAL NOTICE: overdue invoice #INV-8821. Pay immediately: http://invoice-payment-portal.xyz/pay?inv=8821", 1),
    ("Google: Sign-in attempt from Russia. Secure account: http://google-account-secure.biz/secure?mail=you", 1),
    ("Your Uber account charged $189. Not you? Dispute: http://uber-dispute-charge.xyz/dispute?ride=189&card=xxxx", 1),
    ("LinkedIn: You appeared in 99 searches! Upgrade NOW 80% off: http://linkedin-premium-deal.tk/upgrade", 1),
    ("Emergency: family member arrested needs $2000 bail wire transfer immediately. Do not call police. Act NOW.", 1),
]

SAFE_EMAILS = [
    ("Hi team, please find attached the Q3 financial report. Let me know if you have any questions. Best regards, Sarah", 0),
    ("Your Amazon order #112-8821344-5291 has shipped! Expected delivery: Thursday. Track your package in the app.", 0),
    ("Hi John, are you free for a coffee chat this Friday at 2pm? Let me know what works for you. - Mike", 0),
    ("Monthly newsletter: Top 5 productivity tips for remote teams. Unsubscribe at any time from footer link.", 0),
    ("Meeting reminder: Project standup tomorrow at 9am in Conference Room B. Agenda attached. See you there!", 0),
    ("Your GitHub pull request #421 has been reviewed. Two comments added. Please address and re-request review.", 0),
    ("Thank you for your purchase at Walmart. Order total: $47.82. Receipt attached for your records.", 0),
    ("Flight confirmation: AA1234 New York to London, Dec 15. Check-in opens 24 hours before departure.", 0),
    ("Hi, I wanted to follow up on our conversation last week about the marketing strategy. Can we schedule a call?", 0),
    ("Your Spotify Premium renews on Dec 1 for $9.99. Manage subscription at spotify.com/account anytime.", 0),
    ("Python Weekly: This week in Python - new releases, tutorials, and community news. Happy coding!", 0),
    ("Reminder: Your dentist appointment is scheduled for Monday Dec 4 at 10:30am. Reply to confirm or reschedule.", 0),
    ("Team lunch is on Friday at noon. We are going to the Italian place on 5th Ave. Please RSVP by Thursday.", 0),
    ("Your electric bill for November is ready: $82.40. Auto-pay will process on Dec 5. View bill at utility.com.", 0),
    ("Thanks for attending our webinar yesterday! Recording and slides available at our website for 30 days.", 0),
    ("Hi everyone, welcome to the new team member Jane who joins us as Senior Designer starting Monday!", 0),
    ("Your library book The Pragmatic Programmer is due Dec 10. Renew online at library.org/account.", 0),
    ("Code review complete on feature/auth-module. All tests passing. Ready to merge when you approve.", 0),
    ("Happy birthday! Wishing you a wonderful day. Hope we can catch up soon over coffee. Take care.", 0),
    ("Quarterly performance review scheduled for Dec 12. Please complete self-assessment form by Dec 8.", 0),
    ("New blog post: Understanding Docker containers for beginners. Read at our tech blog. Feedback welcome.", 0),
    ("Your CV has been received for the Software Engineer role at TechCorp. We will be in touch within 5 days.", 0),
    ("Package delivered: left at front door at 2:34pm. Photo confirmation in your UPS My Choice app.", 0),
    ("This is a reminder that your car insurance renews Jan 15. No action needed if details unchanged.", 0),
    ("Hi, just checking in on the project timeline. Are we still on track for the December deadline? Thanks", 0),
    ("Congratulations on completing the Python for Data Science course! Download your certificate below.", 0),
    ("IT notice: Scheduled maintenance Sunday 2-4am. Email and VPN may be intermittently unavailable.", 0),
    ("Your annual medical checkup is due. Book an appointment with Dr. Smith at clinic.nhs.uk/book", 0),
    ("Sales report attached for review. Revenue up 12% this quarter. Detailed breakdown in slides.", 0),
    ("Hi, I saw your portfolio and I am interested in discussing a freelance project. Available for a call this week?", 0),
    ("Welcome to Stack Overflow! Complete your profile to get personalized question recommendations.", 0),
    ("Your tax documents for 2023 are ready to download from your payroll portal. Log in with your work credentials.", 0),
    ("Team building event: Escape room booked for Dec 20, 3pm. Transport provided from the office. All welcome!", 0),
    ("Hi Professor, I wanted to ask about the assignment deadline extension due to medical reasons. Attached is proof.", 0),
    ("Thank you for your donation to the Red Cross. Your contribution of $50 helps disaster relief worldwide.", 0),
]

ALL_EMAILS = PHISHING_EMAILS + SAFE_EMAILS


# ─────────────────────────────────────────────────────────────
# 2.  FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────

PHISHING_KEYWORDS = [
    "urgent", "immediately", "verify", "suspended", "limited",
    "winner", "won", "prize", "claim", "congratulations",
    "account", "password", "expire", "update", "confirm",
    "bank", "credit card", "ssn", "social security", "wire transfer",
    "free", "gift", "offer", "deal", "exclusive",
    "click here", "act now", "final notice", "alert",
    "locked", "unusual activity", "suspicious", "resolve",
    "invoice", "overdue", "payment", "customs", "fee",
]

SAFE_KEYWORDS = [
    "meeting", "schedule", "attached", "regards", "team",
    "report", "review", "project", "deadline", "thanks",
    "hi", "hello", "please", "let me know", "following up",
    "reminder", "confirm", "question", "available",
]

SUSPICIOUS_TLDS = [
    ".xyz", ".tk", ".biz", ".cc", ".ru", ".ml",
    ".net", ".info", ".online", ".click", ".link",
]


def extract_features(text: str) -> dict:
    text_lower = text.lower()

    # URL features
    urls          = re.findall(r"http[s]?://\S+", text_lower)
    url_count     = len(urls)
    has_ip_url    = int(bool(re.search(r"http[s]?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", text_lower)))
    suspicious_tld = sum(1 for url in urls for tld in SUSPICIOUS_TLDS if tld in url)
    url_length    = sum(len(u) for u in urls)
    has_at_in_url = int(any("@" in u for u in urls))
    digit_in_url  = int(any(re.search(r"\d", u) for u in urls)) if urls else 0
    num_subdomains = sum(u.count(".") for u in urls)

    # Keyword features
    phish_kw_count = sum(1 for kw in PHISHING_KEYWORDS if kw in text_lower)
    safe_kw_count  = sum(1 for kw in SAFE_KEYWORDS  if kw in text_lower)

    # Text structure
    text_length   = len(text)
    word_count    = len(text.split())
    excl_count    = text.count("!")
    question_count= text.count("?")
    caps_count    = sum(1 for c in text if c.isupper())
    caps_ratio    = caps_count / max(len(text), 1)
    digit_count   = sum(1 for c in text if c.isdigit())

    # Suspicious patterns
    has_money     = int(bool(re.search(r"\$[\d,]+|\d+\s*(million|billion|usd|gbp)", text_lower)))
    has_phone     = int(bool(re.search(r"\+?\d[\d\s\-]{7,}\d", text)))
    has_ssn_mention = int("ssn" in text_lower or "social security" in text_lower)
    has_wire      = int("wire transfer" in text_lower or "western union" in text_lower)
    urgency_score = sum(1 for w in ["urgent", "immediately", "now", "today", "expire", "final", "last chance"] if w in text_lower)
    obfuscated_brand = int(bool(re.search(r"(paypa1|amaz0n|g00gle|micros0ft|app1e)", text_lower)))
    long_url      = int(url_length > 80)

    return {
        "url_count":        url_count,
        "has_ip_url":       has_ip_url,
        "suspicious_tld":   suspicious_tld,
        "url_length":       url_length,
        "has_at_in_url":    has_at_in_url,
        "digit_in_url":     digit_in_url,
        "num_subdomains":   num_subdomains,
        "long_url":         long_url,
        "phish_kw_count":   phish_kw_count,
        "safe_kw_count":    safe_kw_count,
        "text_length":      text_length,
        "word_count":       word_count,
        "excl_count":       excl_count,
        "question_count":   question_count,
        "caps_ratio":       round(caps_ratio, 4),
        "digit_count":      digit_count,
        "has_money":        has_money,
        "has_phone":        has_phone,
        "has_ssn_mention":  has_ssn_mention,
        "has_wire":         has_wire,
        "urgency_score":    urgency_score,
        "obfuscated_brand": obfuscated_brand,
    }


def build_dataframe(emails):
    rows = []
    for text, label in emails:
        feat = extract_features(text)
        feat["label"] = label
        rows.append(feat)
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────
# 3.  TRAIN & EVALUATE
# ─────────────────────────────────────────────────────────────

def train_and_evaluate(df: pd.DataFrame):
    feature_cols = [c for c in df.columns if c != "label"]
    X = df[feature_cols].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    models = {
        "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, random_state=42),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        cv     = cross_val_score(model, X, y, cv=5, scoring="accuracy")

        results[name] = {
            "model":     model,
            "y_pred":    y_pred,
            "y_prob":    y_prob,
            "accuracy":  accuracy_score(y_test, y_pred),
            "roc_auc":   roc_auc_score(y_test, y_prob),
            "cv_mean":   cv.mean(),
            "cv_std":    cv.std(),
            "report":    classification_report(y_test, y_pred, target_names=["Safe", "Phishing"]),
            "cm":        confusion_matrix(y_test, y_pred),
        }

    return results, X_train, X_test, y_train, y_test, feature_cols


# ─────────────────────────────────────────────────────────────
# 4.  VISUALISATION
# ─────────────────────────────────────────────────────────────

def plot_results(results, y_test, feature_cols, df, output_dir="."):
    sns.set_theme(style="darkgrid", palette="muted")
    fig = plt.figure(figsize=(20, 22))
    fig.patch.set_facecolor("#0d1117")
    gs  = gridspec.GridSpec(4, 3, figure=fig, hspace=0.5, wspace=0.4)

    COLORS = {"Phishing": "#ff4444", "Safe": "#44bb88"}
    MODEL_COLORS = ["#58a6ff", "#ff8800", "#bb44ff"]
    model_names  = list(results.keys())

    # ── Row 0: Confusion matrices ──────────────────────────
    for i, (name, res) in enumerate(results.items()):
        ax = fig.add_subplot(gs[0, i])
        ax.set_facecolor("#161b22")
        cm = res["cm"]
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Safe", "Phishing"],
            yticklabels=["Safe", "Phishing"],
            ax=ax, linewidths=0.5, linecolor="#21262d",
            annot_kws={"size": 14, "weight": "bold"},
        )
        ax.set_title(f"{name}\nAccuracy: {res['accuracy']:.1%}",
                     color="white", fontsize=11, pad=10)
        ax.set_xlabel("Predicted", color="#8b949e")
        ax.set_ylabel("Actual",    color="#8b949e")
        ax.tick_params(colors="white")

    # ── Row 1: ROC curves ──────────────────────────────────
    ax_roc = fig.add_subplot(gs[1, :2])
    ax_roc.set_facecolor("#161b22")
    ax_roc.plot([0,1],[0,1], "w--", alpha=0.3, label="Random (AUC=0.50)")
    for i, (name, res) in enumerate(results.items()):
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        ax_roc.plot(fpr, tpr, color=MODEL_COLORS[i], lw=2,
                    label=f"{name} (AUC={res['roc_auc']:.3f})")
    ax_roc.fill_between([0,1],[0,1], alpha=0.05, color="white")
    ax_roc.set_xlabel("False Positive Rate", color="#8b949e")
    ax_roc.set_ylabel("True Positive Rate",  color="#8b949e")
    ax_roc.set_title("ROC Curves — All Models", color="white", fontsize=12)
    ax_roc.legend(facecolor="#21262d", labelcolor="white", fontsize=9)
    ax_roc.tick_params(colors="white")

    # ── Row 1: Model comparison bar ───────────────────────
    ax_bar = fig.add_subplot(gs[1, 2])
    ax_bar.set_facecolor("#161b22")
    metrics = ["accuracy", "roc_auc", "cv_mean"]
    labels  = ["Accuracy", "ROC-AUC", "CV Mean"]
    x = np.arange(len(metrics))
    w = 0.22
    for i, (name, res) in enumerate(results.items()):
        vals = [res[m] for m in metrics]
        bars = ax_bar.bar(x + i*w, vals, w, label=name,
                          color=MODEL_COLORS[i], alpha=0.85, edgecolor="white", linewidth=0.4)
        for bar, v in zip(bars, vals):
            ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f"{v:.2f}", ha="center", va="bottom", color="white", fontsize=7)
    ax_bar.set_xticks(x + w)
    ax_bar.set_xticklabels(labels, color="white", fontsize=9)
    ax_bar.set_ylim(0, 1.15)
    ax_bar.set_title("Model Comparison", color="white", fontsize=11)
    ax_bar.legend(facecolor="#21262d", labelcolor="white", fontsize=7)
    ax_bar.tick_params(colors="white")

    # ── Row 2: Feature importance (Random Forest) ─────────
    ax_fi = fig.add_subplot(gs[2, :2])
    ax_fi.set_facecolor("#161b22")
    rf_model = results["Random Forest"]["model"]
    importances = rf_model.feature_importances_
    idx = np.argsort(importances)[::-1][:15]
    feat_names = [feature_cols[i] for i in idx]
    feat_vals  = importances[idx]
    bars = ax_fi.barh(range(len(feat_names)), feat_vals[::-1],
                      color=sns.color_palette("Blues_r", len(feat_names)),
                      edgecolor="white", linewidth=0.3)
    ax_fi.set_yticks(range(len(feat_names)))
    ax_fi.set_yticklabels(feat_names[::-1], color="white", fontsize=9)
    ax_fi.set_xlabel("Importance Score", color="#8b949e")
    ax_fi.set_title("Top 15 Feature Importances (Random Forest)", color="white", fontsize=12)
    ax_fi.tick_params(colors="white")

    # ── Row 2: Label distribution ─────────────────────────
    ax_dist = fig.add_subplot(gs[2, 2])
    ax_dist.set_facecolor("#161b22")
    counts = df["label"].value_counts()
    wedge_colors = [COLORS["Phishing"], COLORS["Safe"]]
    wedges, texts, autotexts = ax_dist.pie(
        counts, labels=["Phishing", "Safe"],
        colors=wedge_colors, autopct="%1.0f%%",
        startangle=90, textprops={"color": "white"},
        wedgeprops={"edgecolor": "#0d1117", "linewidth": 2},
    )
    for at in autotexts:
        at.set_fontsize(12)
        at.set_fontweight("bold")
    ax_dist.set_title("Dataset Distribution", color="white", fontsize=11)

    # ── Row 3: Feature distributions ──────────────────────
    for col_i, feat in enumerate(["phish_kw_count", "url_count", "urgency_score"]):
        ax_fd = fig.add_subplot(gs[3, col_i])
        ax_fd.set_facecolor("#161b22")
        for lbl, clr, name in [(0, COLORS["Safe"], "Safe"), (1, COLORS["Phishing"], "Phishing")]:
            vals = df[df["label"] == lbl][feat]
            ax_fd.hist(vals, bins=12, alpha=0.7, color=clr, label=name, edgecolor="white", linewidth=0.3)
        ax_fd.set_title(feat.replace("_", " ").title(), color="white", fontsize=10)
        ax_fd.set_xlabel("Value",  color="#8b949e", fontsize=8)
        ax_fd.set_ylabel("Count",  color="#8b949e", fontsize=8)
        ax_fd.legend(facecolor="#21262d", labelcolor="white", fontsize=8)
        ax_fd.tick_params(colors="white")

    # ── Super title ───────────────────────────────────────
    fig.suptitle("Phishing Email Detection — ML Model Analysis",
                 fontsize=16, color="white", y=0.98, fontweight="bold")

    out_path = os.path.join(output_dir, "phishing_detection_report.png")
    plt.savefig(out_path, dpi=140, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    return out_path


# ─────────────────────────────────────────────────────────────
# 5.  LIVE PREDICTION
# ─────────────────────────────────────────────────────────────

def predict_email(text: str, model, feature_cols: list) -> dict:
    feat = extract_features(text)
    X    = np.array([[feat[c] for c in feature_cols]])
    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0]
    return {
        "label":      "PHISHING" if pred == 1 else "SAFE",
        "confidence": round(max(prob) * 100, 1),
        "phish_prob": round(prob[1] * 100, 1),
        "safe_prob":  round(prob[0] * 100, 1),
        "features":   feat,
    }


TEST_EMAILS = [
    ("URGENT: Your bank account suspended! Verify now at http://secure-bank-alert.xyz/verify?id=8821 or lose access!", True),
    ("Hi Sarah, just checking if you are free for the team lunch on Friday at noon. Let me know!", False),
    ("You WON $500 gift card! Claim FREE at http://gift-winner-portal.tk/claim Enter SSN to verify", True),
    ("Your GitHub PR #88 has been approved and merged into main. Great work on the auth refactor!", False),
    ("FINAL NOTICE: Invoice #4821 overdue $2,340. Pay immediately http://invoice-pay-now.biz/pay?inv=4821", True),
    ("Reminder: your dentist appointment is tomorrow at 10am. Reply Y to confirm or call to reschedule.", False),
]


# ─────────────────────────────────────────────────────────────
# 6.  MAIN
# ─────────────────────────────────────────────────────────────

def main():
    SEP  = "=" * 65
    sep2 = "-" * 65

    print(f"\n{SEP}")
    print("  PHISHING EMAIL DETECTION MODEL")
    print(f"  Scikit-learn | Random Forest + Logistic Regression + Gradient Boosting")
    print(SEP)

    # Build dataset
    print(f"\n[1] Building dataset ...")
    df = build_dataframe(ALL_EMAILS)
    print(f"    Total emails   : {len(df)}")
    print(f"    Phishing       : {df['label'].sum()}")
    print(f"    Safe           : {(df['label']==0).sum()}")
    print(f"    Features       : {len(df.columns)-1}")

    # Train
    print(f"\n[2] Training models ...")
    results, X_train, X_test, y_train, y_test, feature_cols = train_and_evaluate(df)

    # Results
    print(f"\n[3] Model Results")
    print(sep2)
    best_name, best_res = max(results.items(), key=lambda x: x[1]["accuracy"])
    for name, res in results.items():
        marker = " <-- BEST" if name == best_name else ""
        print(f"\n  [{name}]{marker}")
        print(f"    Accuracy   : {res['accuracy']:.4f} ({res['accuracy']*100:.2f}%)")
        print(f"    ROC-AUC    : {res['roc_auc']:.4f}")
        print(f"    CV Score   : {res['cv_mean']:.4f} (+/- {res['cv_std']:.4f})")
        print(f"\n  Classification Report:")
        for line in res["report"].strip().split("\n"):
            print(f"    {line}")

    # Confusion matrix text
    print(f"\n[4] Confusion Matrix ({best_name})")
    print(sep2)
    cm = best_res["cm"]
    print(f"               Predicted Safe   Predicted Phishing")
    print(f"  Actual Safe       {cm[0][0]:<15}  {cm[0][1]}")
    print(f"  Actual Phishing   {cm[1][0]:<15}  {cm[1][1]}")
    tn, fp, fn, tp = cm.ravel()
    print(f"\n    True Negatives  (Safe correctly identified)     : {tn}")
    print(f"    False Positives (Safe wrongly flagged)           : {fp}")
    print(f"    False Negatives (Phishing missed)                : {fn}")
    print(f"    True Positives  (Phishing correctly caught)      : {tp}")

    # Plot
    print(f"\n[5] Generating visualisation ...")
    best_model = best_res["model"]
    img_path = plot_results(results, y_test, feature_cols, df, output_dir=".")
    print(f"    Saved -> {img_path}")

    # Live predictions
    print(f"\n[6] Live Prediction Demo ({best_name})")
    print(sep2)
    for email_text, is_phishing in TEST_EMAILS:
        res  = predict_email(email_text, best_model, feature_cols)
        correct = (res["label"] == "PHISHING") == is_phishing
        status  = "[CORRECT]" if correct else "[WRONG]  "
        print(f"\n  {status} Result: {res['label']} ({res['confidence']}% confident)")
        print(f"           Safe: {res['safe_prob']}%  |  Phishing: {res['phish_prob']}%")
        print(f"           Email: {email_text[:75]}{'...' if len(email_text)>75 else ''}")

    print(f"\n{SEP}")
    print("  DONE. Check phishing_detection_report.png for full visual report.")
    print(SEP)

    return best_model, feature_cols, results


if __name__ == "__main__":
    main()
