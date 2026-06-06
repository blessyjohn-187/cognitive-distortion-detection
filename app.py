import streamlit as st
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

# Load trained model
model = joblib.load("cognitive_model.pkl")

st.title("Scenario-Based Cognitive Distortion Assessment")

# List of questions
questions = [
    "Imagine you are late for class because of traffic. Write how this delay might affect your day.",
    "While eating, you accidentally drop your mobile phone. Explain what problems you think could happen because of this.",
    "You are about to take a test, but you realize you left your pen at home. Reflect on how forgetting your pen might affect your performance.",
    "A friend in the library looks at you and seems upset. Why do you think your friend might be upset?",
    "During a group game, your teammate suddenly stops listening and starts looking at their phone. What do you think this means?",
    "You tell a joke in class, but no one laughs. Explain how you think others might interpret your actions.",
    "You were part of a class project, and it does not go well. Indicate your sense of responsibility for the outcome.",
    "While helping to arrange chairs, someone falls nearby. Share your thoughts on whether this was your fault.",
    "After talking with a friend, you notice they look upset. Describe how connected you feel to their mood.",
    "While writing class notes, your pen slips and you make a small mistake. Reflect on what this says about your overall ability.",
    "A friend forgets to return a book they promised. Describe how this influences your view of friends.",
    "You spill water on your desk while doing homework. Share what this incident makes you think about handling small tasks."
]

# Collect responses
responses = []
for i, q in enumerate(questions, start=1):
    st.markdown(f"<p style='font-size:18px; font-weight:bold;'>{i}. {q}</p>", unsafe_allow_html=True)
    answer = st.text_area(f"Your answer for question {i}", key=f"q{i}", height=100)
    responses.append(answer)

# Predict button
if st.button("Submit"):
    if all(responses):
        # Get probability predictions
        probs = model.predict_proba(responses)
        labels = model.classes_
        avg_probs = probs.mean(axis=0)

        # Prepare results
        results = {}
        for i, label in enumerate(labels):
            score = round(avg_probs[i] * 100, 2)
            if label.lower() == "no distortion":
                if score > 60:
                    level = "Healthy thinking pattern"
                elif score > 30:
                    level = "Mostly healthy"
                else:
                    level = "Possible distortion present"
            else:
                if score < 30:
                    level = "Low tendency"
                elif score < 60:
                    level = "Moderate tendency"
                else:
                    level = "High tendency"
            results[label] = {"score": score, "level": level}

        # Display results as table
        st.subheader("Cognitive Distortion Tendency Report")
        df_results = pd.DataFrame({
            "Distortion Type": list(results.keys()),
            "Tendency Score (%)": [v["score"] for v in results.values()],
            "Interpretation": [v["level"] for v in results.values()]
        })
        st.table(df_results)

        
        # Bar chart visualization
        st.subheader("Tendency Score Visualization")
        fig, ax = plt.subplots()
        ax.bar(df_results["Distortion Type"], df_results["Tendency Score (%)"], color="#004080")
        ax.set_ylabel("Score (%)")
        ax.set_ylim(0, 100)
        plt.xticks(rotation=45, ha="right")
        st.pyplot(fig)

        # ---- Top TF-IDF Words Actually Present in Responses ----
        st.subheader("Model Explainability (Top TF-IDF Words in Your Answers)")

        tfidf = model.named_steps['tfidf']
        clf = model.named_steps['clf']

        # Transform responses into feature matrix
        X_resp = tfidf.transform(responses)
        feature_names = tfidf.get_feature_names_out()

        # Get coefficients per class
        coefficients = clf.coef_

        for i, label in enumerate(clf.classes_):
            st.markdown(f"**{label}**")
            # Sort top 20 words for this class
            top_idx = coefficients[i].argsort()[::-1][:20]
            top_words = [(feature_names[j], coefficients[i][j]) for j in top_idx]
            
            # Filter only words that appear in responses
            words_in_resp = []
            for word, coef in top_words:
                # Check if the word appears in any response (case insensitive)
                if any(word in ans.lower().split() for ans in responses):
                    words_in_resp.append((word, round(coef, 4)))
            
            if words_in_resp:
                for w, c in words_in_resp:
                    st.write(f"{w}: {c}")
            else:
                st.write("No top words from this class appear in your answers.")
            

    else:
        st.warning("Please answer all questions before submitting.")