\section{Part B: Extending 1PL IRT to 2PL IRT}

\subsection{Formal Description}

IRT was the strongest individual model in Part A, achieving validation
and test accuracies of 0.7060 and 0.7067, respectively. However, 1PL IRT
assumes that every question has the same discrimination:

\[
P(c_{ij}=1\mid\theta_i,\beta_j)
=
\sigma(\theta_i-\beta_j).
\]

Thus, questions may differ in difficulty $\beta_j$, but not in how
strongly they distinguish students of different abilities. We hypothesize
that this assumption may underfit item-specific differences in
discrimination.

We therefore extend 1PL to a 2PL model by introducing a
question-specific discrimination parameter $a_j$:

\[
P(c_{ij}=1\mid\theta_i,\beta_j,a_j)
=
\sigma\left(a_j(\theta_i-\beta_j)\right).
\]

When $a_j=1$ for all $j$, the model reduces to 1PL. The log-likelihood is

\[
\ell(\theta,\beta,a)
=
\sum_{(i,j)\in\Omega}
\left[
c_{ij}a_j(\theta_i-\beta_j)
-
\log\left(1+e^{a_j(\theta_i-\beta_j)}\right)
\right].
\]

Writing $p_{ij}=\sigma(a_j(\theta_i-\beta_j))$, the gradients are

\[
\frac{\partial\ell}{\partial\theta_i}
=
\sum_j a_j(c_{ij}-p_{ij}),
\qquad
\frac{\partial\ell}{\partial\beta_j}
=
-\sum_i a_j(c_{ij}-p_{ij}),
\]

\[
\frac{\partial\ell}{\partial a_j}
=
\sum_i(\theta_i-\beta_j)(c_{ij}-p_{ij}).
\]

To prevent extreme discrimination estimates, we additionally use

\[
\ell_{\mathrm{reg}}
=
\ell-\frac{\gamma}{2}\sum_j(a_j-1)^2,
\]

which shrinks $a_j$ toward the 1PL value of 1. We train for 50 iterations
with learning rate 0.01, matching the Part A IRT setup.


\subsection{Figure}

Figure~\ref{fig:icc} illustrates the main difference between the models.
The 1PL curves have identical slopes, whereas 2PL learns different slopes
for different questions.

\begin{figure}[h]
    \centering
    \includegraphics[width=0.78\linewidth]{figs/partB_icc_comparison.png}
    \caption{Item characteristic curves under 1PL and the
    validation-selected 2PL model ($\gamma=1$).}
    \label{fig:icc}
\end{figure}


\subsection{Comparison and Analysis}

We selected $\gamma$ from
$\{0.01,0.1,1,10,100\}$ using validation accuracy only and evaluated the
test set only after selecting $\gamma^*=1$.

\begin{table}[h]
\centering
\begin{tabular}{lcc}
\toprule
Model & Validation & Test \\
\midrule
1PL & 0.7060 & \textbf{0.7067} \\
2PL, $\gamma=0$ & 0.7082 & -- \\
2PL, $\gamma=0.1$ & 0.7084 & -- \\
2PL, $\gamma=1$ & \textbf{0.7089} & 0.7062 \\
2PL, $\gamma=10$ & 0.7084 & -- \\
2PL, $\gamma=100$ & 0.7060 & -- \\
\bottomrule
\end{tabular}
\caption{1PL and 2PL performance.}
\end{table}

The selected 2PL model improves validation accuracy by 0.29 percentage
points, but its test accuracy is 0.05 percentage points below 1PL.
Therefore, the additional flexibility does not clearly improve
generalization.

To investigate why, we compared training and validation log-likelihood.

\begin{figure}[h]
    \centering
    \includegraphics[width=0.78\linewidth]{figs/partB_train_val_gap.png}
    \caption{Training and validation log-likelihood for 1PL and
    unregularized 2PL.}
    \label{fig:ll}
\end{figure}

The training advantage of 2PL grows throughout optimization, ending
1185.8 nats above 1PL. In contrast, after approximately 20 iterations,
2PL validation log-likelihood deteriorates and ends 63.2 nats below 1PL.
Interestingly, its validation accuracy remains slightly higher. This
suggests that the extra $a_j$ parameters improve training fit but may
produce increasingly overconfident probability estimates without
improving the classification boundary.


\subsection{Limitations}

We first hypothesized that questions with fewer observations would have
less stable discrimination estimates. To test this, we trained 2PL on
10 bootstrap samples and measured the standard deviation of each $a_j$.
However, observation count and parameter instability had only weak
correlations ($r=0.106$ without shrinkage and $r=0.115$ with
$\gamma=1$), so our experiment does not support sparsity alone as the
main explanation.

A second limitation is that unconstrained 2PL can learn negative
discrimination. Seven of 1774 questions had $a_j<0$ under
$\gamma=0$, with a minimum of $-0.87$. Such values imply that higher
modeled ability decreases the probability of answering correctly and may
reflect noise, multidimensional ability, or model misspecification.

Possible extensions include using question-specific shrinkage, enforcing
$a_j>0$ through $a_j=e^{\eta_j}$, or extending the model to 3PL with a
question-specific guessing parameter.