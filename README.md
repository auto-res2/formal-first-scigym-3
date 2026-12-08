# formal-first-scigym-3

SciGym-small で、プロンプトのひな形に、反応の要素の書き方の指示と、答えの形の例を足す手法を、足す前のひな形（[formal-first-scigym-2](https://github.com/auto-res2/formal-first-scigym-2)）と比べる研究。

- 宣言と検証の結果は `formal/claims.json`。
- 実験コードは `src/`。引用する研究のコードと、プロンプトのひな形だけが違う。
- 論文は `paper/main.tex`。値、判定、主張の番号は、`formal/claims.json` からの埋め込みで書く。
- 検証機構は [formal-first-verification](https://github.com/auto-res2/formal-first-verification)。workflow と hook の設定が、commit で指す。
