# -*- coding: utf-8 -*-
# EN: Renders the cited pages of source PDFs with red boxes for the appendix of main.tex (needs paper/materials/*.pdf, pypdfium2, Pillow).
"""Страницы материалов с красными рамками вокруг цитируемых мест.

PAGES: метка -> (файл в materials/, номер страницы PDF, [(начало, конец, включать_конец)], подпись).
Поиск ведётся по тексту страницы, поэтому фразы-якоря выбраны так, чтобы целиком помещаться
в одну строку исходного PDF (иначе разрыв строки ломает поиск).

render_sources(matdir, outdir) рисует все страницы и возвращает {метка: путь}.
"""
import os

PAGES = {
    # ---------------------------------------------------------------- тема 1.12
    "T17": ("topics2025.pdf", 17, [("1.12 Orbit recovery", None, True)],
            r"\texttt{topics2025.pdf}, с.~17: модель, метрика $d_\cG$, средние тест-функций, Предположение~1 "
            r"(Assumption~1), функционал $L(\theta,z)$."),
    "T18": ("topics2025.pdf", 18, [("Lack-of-identifiability", "is a tuning parameter.", True)],
            r"\texttt{topics2025.pdf}, с.~18: множество минимумов функционала и штраф $\mathrm{pen}(\theta)$."),
    # ---------------------------------------------------------------- рукопись о смесях
    "G3": ("GMMmain.pdf", 3, [("1.2 Generalized method of moments", None, True)],
           r"\texttt{GMMmain.pdf}, с.~3: раздел~1.2, схема обобщённого метода моментов и наблюдаемые $Z_j$."),
    "G4": ("GMMmain.pdf", 4, [("In this paper, we consider", "(1.4)", True)],
           r"\texttt{GMMmain.pdf}, с.~4: локализованные линейные тест-функции; лемма~1.1, формулы (1.3) и (1.4)."),
    "G5": ("GMMmain.pdf", 5, [("1.3 Objective function", "(1.7)", True)],
           r"\texttt{GMMmain.pdf}, с.~5: статистики $C_j$, $Z_j$, формула (1.7)."),
    "G6": ("GMMmain.pdf", 6, [("Introduce the objective functions", "Altogether leads to the following approach", False)],
           r"\texttt{GMMmain.pdf}, с.~6: целевые функции $L_0$, $L_1$, формула (1.8) и штрафы "
           r"$\mathrm{pen}(\mu)$, $\mathrm{pen}(m)$."),
    "G7": ("GMMmain.pdf", 7, [("2.1 Dimension-free formulation", "2.2 Unknown number of Gaussian components", False)],
           r"\texttt{GMMmain.pdf}, с.~7: раздел~2.1, формулировка без размерности: $\nu$, $\nu_1$, веса $w_{j,k}$, "
           r"формулы (2.1)--(2.4)."),
    # ---------------------------------------------------------------- Bandeira и соавторы
    "B13": ("1712.10163v4.pdf", 13, [("Definition 2.14.", "for all i", True)],
            r"\texttt{1712.10163v4.pdf}, с.~13: определение~2.14 и теорема~2.15 (хватает порядка $\sg^{2d}$ наблюдений). "
            r"В этой статье $d$ --- степень инвариантов, а не размерность."),
    "B14": ("1712.10163v4.pdf", 14, [("Theorem 2.16. For any", "Via a standard argument", False)],
            r"\texttt{1712.10163v4.pdf}, с.~14: теорема~2.16 (меньше $c_d\sg^{2d}$ наблюдений не хватает)."),
    "B29": ("1712.10163v4.pdf", 29, [("Theorem 4.1.", "Recall that the equality", False)],
            r"\texttt{1712.10163v4.pdf}, с.~29: теорема~4.1 (для конечной абелевой группы инварианты степени $\le3$ "
            r"разделяют типичные орбиты)."),
    "K8": ("2006.15202v1.pdf", 8, [("Theorem 2.1.", "From (2.11) it is clear", False)],
           r"\texttt{2006.15202v1.pdf}, с.~8: теорема~2.1 (разложение логарифма правдоподобия при большом шуме)."),
    # ---------------------------------------------------------------- цена при большом шуме
    "PW8": ("perry2019_sample_complexity.pdf", 8, [("Theorem 1. Fix d > 2", None, True)],
            r"\texttt{perry2019\_sample\_complexity.pdf}, с.~8: теорема~1 "
            r"(для типичного сигнала $n\le C\sg^6\eps^{-2}$ недостаточно никакой оценке)."),
    "RO4": ("romanov2021_highdim.pdf", 4, [("Theorem 2.1 The sample complexity", "Theorem 2.1, the lower bound", False)],
            r"\texttt{romanov2021\_highdim.pdf}, с.~4: теорема~2.1 (порог $\alpha=2$; порядок пределов "
            r"$\lim_{\eps\to0}\lim_{d\to\infty}$)."),
    # ---------------------------------------------------------------- эффективность GMoM
    "BG7": ("balanov2026_gmom.pdf", 7, [("Theorem 1.1 (Informal statement", "Figure 1 illustrates", False)],
            r"\texttt{balanov2026\_gmom.pdf}, с.~7: теорема~1.1 --- при малом SNR оптимально взвешенный GMoM "
            r"имеет ту же ведущую асимптотическую ковариацию, что и максимальное правдоподобие."),
    "BG9": ("balanov2026_gmom.pdf", 9,
            [("Theorem 1.2 (Informal statement", "1.3 Related work", False),
             ("the optimally weighted GMoM estimator, using the inverse of the asymptotic",
              "However, this notion of optimality", False),
             ("In general, a finite collection of moment conditions need not span",
              "informative order and are weighted optimally.", True)],
            r"\texttt{balanov2026\_gmom.pdf}, с.~9: теорема~1.2 (слоистая геометрия низкого SNR); формулировка "
            r"классической оптимальности веса $W=\Sigma^{-1}$ внутри выбранного семейства моментов; и условие "
            r"равенства с границей Крамера--Рао --- функция вклада должна лежать в замкнутой линейной оболочке "
            r"выбранных моментных функций."),
    # ---------------------------------------------------------------- неравномерные сдвиги
    "AP1": ("abbe2019_aperiodic.pdf", 1, [("Previous work showed that", "We propose two additional algorithms", False)],
            r"\texttt{abbe2019\_aperiodic.pdf}, с.~1: при равномерном распределении сдвигов сложность "
            r"$\omega(1/\mathrm{SNR}^3)$, при апериодическом --- $\omega(1/\mathrm{SNR}^2)$."),
    "SO3": ("bendory2026_so3.pdf", 3,
            [("signal and the rotation distribution are identifiable from the second moment, which implies",
              "This result complements our previous work", False)],
            r"\texttt{bendory2026\_so3.pdf}, с.~3: орбита сигнала и распределение поворотов определяются вторым "
            r"моментом, откуда сложность $\sg^4$."),
    # ------------------------------------------------- конечно-выборочная теория и адаптация
    "SP6": ("spokoiny2012_finite_sample.pdf", 6, [("(ED0) There exist", None, True)],
            r"\texttt{spokoiny2012\_finite\_sample.pdf}, с.~6: локальные условия $(ED_0)$, $(ED_1)$, $(L_0)$. "
            r"Матрица $V_0$ прямо названа задающей локальную геометрию в окрестности $\theta^*$; окрестности "
            r"$\Theta_0(r)=\{\theta:\|V_0(\theta-\theta^*)\|\le r\}$ --- эллиптические шары по этой матрице."),
    "SP7": ("spokoiny2012_finite_sample.pdf", 7, [("(I) There is a constant", "2.2. Global conditions", False)],
            r"\texttt{spokoiny2012\_finite\_sample.pdf}, с.~7: условие локальной идентифицируемости $(I)$: "
            r"$a^2D_0^2\succeq V_0^2$."),
    "SP10": ("spokoiny2012_finite_sample.pdf", 10, [("Theorem 3.1. Assume", "Remark 3.1.", False)],
             r"\texttt{spokoiny2012\_finite\_sample.pdf}, с.~10: теорема~3.1 --- основное квадратичное зажатие "
             r"при условии $D_0^2(1-\delta)-\varrho V_0^2\succeq0$, где $\varrho\ge3\nu_0\omega(r)$, "
             r"$\delta\ge\delta(r)$."),
    "SP13": ("spokoiny2012_finite_sample.pdf", 13, [("Corollary 3.4 yields", "3.3. Spread.", False)],
             r"\texttt{spokoiny2012\_finite\_sample.pdf}, с.~13: разложение Фишера $D_\epsilon(\tilde\theta-"
             r"\theta^*)\approx\xi_\epsilon$ и отсюда достижение границы Крамера--Рао."),
    "ED13": ("spokoiny2012_effective_dim.pdf", 13, [("Theorem 2.1. Suppose", "Remark 2.1.", False)],
             r"\texttt{spokoiny2012\_effective\_dim.pdf}, с.~13: теорема~2.1 --- концентрация штрафованной "
             r"оценки в $\Theta_{0,G}(r_G)$ с вероятностью $1-3e^{-x}$."),
    "AL3": ("andresen2016_alternation.pdf", 3,
            [("Theorem 2.2 provides", "Under slightly stronger", False),
             ("The alternation maximization procedure can be understood", None, True)],
            r"\texttt{andresen2016\_alternation.pdf}, с.~3: процедура поочерёдной максимизации --- частный случай "
            r"EM; теорема~2.2 даёт нужное число шагов $K$; результаты резки при малом $p^*/\sqrt n$."),
    "AL14": ("andresen2016_alternation.pdf", 14, [("Theorem 2.2. Assume", None, True)],
             r"\texttt{andresen2016\_alternation.pdf}, с.~14: теорема~2.2 --- при выполнении $(ED_0)$, $(ED_1)$, "
             r"$(L_0)$, $(L_r)$, $(E_r)$ и условий на начальное приближение итерации $\tilde\theta_k$ при всех "
             r"$k$ удовлетворяют разложению Фишера с вероятностью $1-8e^{-x}-\beta(A)$."),
    "PT7": ("spokoiny2009_propagation_tuning.pdf", 7, [("2.2. Choice of the critical values", None, True)],
            r"\texttt{spokoiny2009\_propagation\_tuning.pdf}, с.~7: условие распространения --- критические "
            r"значения $z_1,\dots,z_{K-1}$ выбираются из требования к качеству процедуры при простейшей "
            r"гипотезе $\theta_1=\dots=\theta_K=\theta$."),
    # ------------------------------------------------- новая редакция рукописи о смесях
    "PS9": ("gmm_problem_statement.pdf", 9,
            [("3.1 Relation to the scale derivative", None, True)],
            r"\texttt{gmm\_problem\_statement.pdf}, с.~9: радиальный момент как производная по "
            r"масштабу, формулы~(20)--(21), и восстановление дисперсии компоненты "
            r"$\sg^2=s^2q/(1-q)$, формулы~(22)--(23)."),
    "PS10": ("gmm_problem_statement.pdf", 10,
             [("For every", "Thus, while the parameters", False),
              ("3.3 A compensated radial moment", None, True)],
             r"\texttt{gmm\_problem\_statement.pdf}, с.~10: вклады соседних компонент (24)--(25) и "
             r"формула (26) для дисперсии; ниже --- компенсированный радиальный момент с нулевым "
             r"интегралом и его устойчивость к равномерному фону."),
    "PT17": ("spokoiny2009_propagation_tuning.pdf", 17, [("Theorem 3.8. Suppose", "Proof.", False)],
             r"\texttt{spokoiny2009\_propagation\_tuning.pdf}, с.~17: теорема~3.8 --- для индекса $k^*$, "
             r"определённого балансным соотношением, выполняется условие малого смещения."),
}


def render_sources(matdir, outdir, scale=2.0, pad=4.0, strict=False):
    """Рисует страницы материалов с красными рамками; возвращает {метка: путь относительно корня} или {}."""
    try:
        import pypdfium2 as pdfium
        import pypdfium2.raw as raw
        from PIL import Image, ImageDraw
    except ImportError:
        return {}

    def uch(tp, k):
        try:
            return chr(raw.FPDFText_GetUnicode(tp.raw, k))
        except Exception:
            return ""

    def find(tp, phrase, start=0):
        s = tp.search(phrase, index=start, match_case=True)
        r = s.get_next()
        s.close()
        if r is None:
            raise ValueError(f"фраза не найдена: {phrase!r}")
        return r

    out, bad = {}, []
    os.makedirs(outdir, exist_ok=True)
    for lab, (fn, pg, boxes, _) in PAGES.items():
        path = os.path.join(matdir, fn)
        if not os.path.exists(path):
            continue
        page = pdfium.PdfDocument(path)[pg - 1]
        tp = page.get_textpage()
        nch = tp.count_chars()
        W, H = page.get_size()
        img = page.render(scale=scale).to_pil().convert("RGB")
        dr = ImageDraw.Draw(img)
        try:
            for a, b, inc in boxes:
                ia, _ = find(tp, a)
                if b is None:
                    ie = nch
                else:
                    ib, cb = find(tp, b, ia)
                    ie = ib + cb if inc else ib
                    if inc:
                        while ie < nch and uch(tp, ie) not in "\r\n":
                            ie += 1
                bx = [tp.get_charbox(k) for k in range(ia, ie) if uch(tp, k) not in "\r\n \t"]
                bx = [q for q in bx if q[2] > q[0] and q[3] > q[1]]
                x0 = max(min(q[0] for q in bx) - pad, 2)
                y0 = max(min(q[1] for q in bx) - pad, 2)
                x1 = min(max(q[2] for q in bx) + pad, W - 2)
                y1 = min(max(q[3] for q in bx) + pad, H - 2)
                dr.rectangle([x0 * scale, (H - y1) * scale, x1 * scale, (H - y0) * scale],
                             outline=(220, 0, 0), width=int(2 * scale))
        except ValueError as e:
            bad.append((lab, str(e)))
            if strict:
                raise
            continue
        name = f"{lab}_{os.path.splitext(fn)[0].replace('.', '_')}_p{pg}.png"
        # страницы --- чёрный текст на белом плюс красная рамка: палитра из 32 цветов
        # сохраняет и читаемость, и цвет рамки, но файл в несколько раз меньше
        img.convert("P", palette=Image.ADAPTIVE, colors=32).save(os.path.join(outdir, name), optimize=True)
        out[lab] = "src/" + name
    if bad:
        print("не отрисованы:", bad)
    return out
