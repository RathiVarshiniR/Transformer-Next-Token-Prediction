# Transformer-Based Next-Token Prediction Using Self-Attention

## 📌 Project Overview

This project demonstrates the development of a small Transformer-based language model for next-token prediction using PyTorch.

The model learns patterns from a custom text corpus and predicts the next character based on the preceding sequence. It implements the fundamental components of Transformer architecture, including token embeddings, positional embeddings, scaled dot-product self-attention, causal masking, and feed-forward neural networks.

The project is designed to provide a practical understanding of how Transformer models process sequential data and perform autoregressive text generation.

## 🎯 Objectives

- Understand the fundamentals of Transformer architecture.
- Implement scaled dot-product self-attention from scratch.
- Understand Query, Key, and Value projections.
- Apply causal masking to prevent access to future tokens.
- Train a next-token prediction model using PyTorch.
- Evaluate model performance using loss, accuracy, and perplexity.
- Generate text using autoregressive prediction.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Deep Learning Framework:** PyTorch
- **Libraries:** NumPy, Matplotlib
- **Platform:** Google Colab
- **Dataset:** Custom text corpus

## 🧠 Model Architecture

The model consists of the following components:

1. **Character-Level Tokenization:** Converts characters into numerical token IDs.
2. **Token Embeddings:** Represents each token as a dense vector.
3. **Positional Embeddings:** Provides information about token positions.
4. **Self-Attention:** Computes relationships between tokens using Query, Key, and Value representations.
5. **Causal Masking:** Ensures that each position attends only to previous and current tokens.
6. **Feed-Forward Network:** Processes the attention output.
7. **Linear Prediction Head:** Produces next-token prediction scores.

### Attention Mechanism

The scaled dot-product attention mechanism is:

\[
Attention(Q,K,V) =
softmax\left(\frac{QK^T}{\sqrt{d_k}}+M\right)V
\]

Where:
- Q = Query
- K = Key
- V = Value
- \(d_k\) = Key dimension
- M = Causal attention mask

## 📂 Project Structure

```text
Transformer-Next-Token-Prediction/
│
├── Transformer_Next_Token_Prediction.ipynb
└── README.md
```

## ⚙️ Implementation Workflow

1. Import the required libraries and configure the execution environment.
2. Create and explore a custom text corpus.
3. Build a character-level vocabulary and tokenizer.
4. Prepare input-target sequences for next-token prediction.
5. Implement scaled dot-product causal self-attention.
6. Construct the Transformer block.
7. Build the complete next-token prediction model.
8. Train the model using the AdamW optimizer and cross-entropy loss.
9. Evaluate the model using validation loss, accuracy, and perplexity.
10. Visualize training performance and attention weights.
11. Generate text autoregressively.
12. Save the trained model checkpoint.

## 📊 Model Evaluation

The model is evaluated using:

| Metric | Description |
|---|---|
| Training Loss | Measures prediction error on training data. |
| Validation Loss | Measures prediction error on unseen validation data. |
| Next-Character Accuracy | Measures the percentage of correctly predicted next characters. |
| Perplexity | Measures how uncertain the model is when predicting the next token. |

Actual evaluation values are generated when the notebook is executed.

## 🚀 How to Run the Project

1. Open the notebook:

   [Transformer_Next_Token_Prediction.ipynb](Transformer_Next_Token_Prediction.ipynb)

2. Open it in [Google Colab](https://colab.research.google.com/).
3. Run the notebook cells sequentially.
4. Allow the model to train.
5. Observe the evaluation metrics, visualizations, and generated text.

No external dataset download is required because the project uses a custom text corpus.

## 📈 Expected Outcomes

- Understanding of the core components of Transformer architecture.
- Practical implementation of causal self-attention.
- A trained character-level next-token prediction model.
- Visualization of training and validation loss.
- Autoregressive text generation based on a given prompt.

## 🔮 Future Enhancements

- Use a larger and more diverse text dataset.
- Implement subword tokenization.
- Extend the architecture to multi-head self-attention.
- Introduce multiple Transformer blocks.
- Experiment with different embedding dimensions and hyperparameters.
- Compare model performance across different datasets.

## ⚠️ Limitations

This project uses a small custom corpus and a simplified Transformer architecture with character-level tokenization, one attention head, and one Transformer block. Therefore, it is intended for educational purposes and does not provide the capabilities of large-scale language models.

## 👩‍💻 Author

**Rathi Varshini R**

GitHub: [@RathiVarshiniR](https://github.com/RathiVarshiniR)

---

⭐ If you find this project useful, consider giving the repository a star.
