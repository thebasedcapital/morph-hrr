/-!
# Formal Kernel-Checked Verification of `morph-hrr` v1.0 / v1.1 Algebraic Foundations

Pure-kernel Lean 4 proofs (zero Mathlib, zero external packages, zero `sorry`,
zero custom `axiom`, zero `native_decide`) of the core algebraic invariants
underlying `morph-hrr`:
1. Exact 2x2 and arbitrary-depth `2^k` Walsh-Hadamard (FWHT) & two-stage
   signed Klartag-Hadamard mixing invertibility and isometry.
2. Exact zero cross-talk, additive similarity decomposition, and role
   orthogonality for 4-slot Orthogonal Subspace Carving (OSC).
3. Non-commutative SU(2) quaternion (`GHRR`) norm multiplicativity (Euler's
   four-square identity), associativity, exact right-unbinding, and
   explicit non-commutativity witness.
4. Exact b-bit quantized-phase FHRR (`qFHRR`) modular group binding/unbinding.
5. Exact 2x2 block rotation (`RFF` shift equivariance) norm preservation,
   invertibility, and composition laws.
6. Peel-off Orthogonal Matching Pursuit (OMP) exact coefficient recovery,
   Pythagorean energy decomposition, and strict residual reduction law.
-/

/-! ## Section 1: Exact Walsh-Hadamard & Signed Klartag-Hadamard Mixing Laws -/

/-- Radix-2 Hadamard butterfly on an integer pair `(a, b)`. -/
def H2 (u : Int × Int) : Int × Int :=
  (u.1 + u.2, u.1 - u.2)

/-- 2D integer inner product. -/
def dot2 (u v : Int × Int) : Int :=
  u.1 * v.1 + u.2 * v.2

/-- 2D scalar multiplication. -/
def scale2 (c : Int) (u : Int × Int) : Int × Int :=
  (c * u.1, c * u.2)

/-- 2D pointwise Hadamard / Rademacher sign multiplication. -/
def signMul2 (s u : Int × Int) : Int × Int :=
  (s.1 * u.1, s.2 * u.2)

/-- Predicate asserting a 2D vector consists of Rademacher signs (`±1`). -/
def IsSign2 (s : Int × Int) : Prop :=
  s.1 * s.1 = 1 ∧ s.2 * s.2 = 1

/-- Two-stage Klartag-Hadamard mixing on 2D pairs: `H2 (s2 * H2 (s1 * x))`. -/
def mix2 (s1 s2 x : Int × Int) : Int × Int :=
  H2 (signMul2 s2 (H2 (signMul2 s1 x)))

/-- Exact inverse two-stage Klartag-Hadamard unmixing on 2D pairs. -/
def unmix2 (s1 s2 y : Int × Int) : Int × Int :=
  signMul2 s1 (H2 (signMul2 s2 (H2 y)))

/-- Applying the 2x2 Hadamard butterfly twice scales any pair by `2`. -/
theorem hadamard2_involutive (u : Int × Int) : H2 (H2 u) = scale2 2 u := by
  rcases u with ⟨a, b⟩
  simp [H2, scale2]
  constructor <;> omega

/-- 2x2 Hadamard butterfly preserves inner products up to exact factor `2`. -/
theorem hadamard2_dot_preserve (u v : Int × Int) :
    dot2 (H2 u) (H2 v) = 2 * dot2 u v := by
  rcases u with ⟨u1, u2⟩
  rcases v with ⟨v1, v2⟩
  simp only [H2, dot2]
  grind

/-- Multiplying twice by a Rademacher sign vector (`s i * s i = 1`) is the identity. -/
theorem rademacher_involutive {n : Nat} (s x : Fin n → Int)
    (hs : ∀ i, s i * s i = 1) :
    (fun i => s i * (s i * x i)) = x := by
  funext i
  rw [← Int.mul_assoc, hs i, Int.one_mul]

/-- Pairwise Rademacher sign involution. -/
theorem rademacher2_involutive (s x : Int × Int) (hs : IsSign2 s) :
    signMul2 s (signMul2 s x) = x := by
  rcases s with ⟨s1, s2⟩
  rcases x with ⟨x1, x2⟩
  rcases hs with ⟨h1, h2⟩
  simp only [signMul2] at *
  rw [← Int.mul_assoc, h1, Int.one_mul, ← Int.mul_assoc, h2, Int.one_mul]

/-- Pairwise Rademacher sign multiplication preserves inner products. -/
theorem rademacher2_dot_preserve (s u v : Int × Int) (hs : IsSign2 s) :
    dot2 (signMul2 s u) (signMul2 s v) = dot2 u v := by
  rcases s with ⟨s1, s2⟩
  rcases u with ⟨u1, u2⟩
  rcases v with ⟨v1, v2⟩
  rcases hs with ⟨h1, h2⟩
  simp only [signMul2, dot2]
  have e1 : (s1 * u1) * (s1 * v1) = (s1 * s1) * (u1 * v1) := by grind
  have e2 : (s2 * u2) * (s2 * v2) = (s2 * s2) * (u2 * v2) := by grind
  rw [e1, e2, h1, h2, Int.one_mul, Int.one_mul]

/-- Exact 2D invertibility of two-stage signed Klartag-Hadamard mixing. -/
theorem klartag_mix2_inverse (s1 s2 x : Int × Int)
    (h1 : IsSign2 s1) (h2 : IsSign2 s2) :
    unmix2 s1 s2 (mix2 s1 s2 x) = scale2 4 x := by
  unfold unmix2 mix2
  have hscale : ∀ (c : Int) (s u : Int × Int),
      signMul2 s (scale2 c u) = scale2 c (signMul2 s u) := by
    intro c s u
    rcases s with ⟨a, b⟩
    rcases u with ⟨x1, x2⟩
    simp only [signMul2, scale2]
    grind
  have hH2scale : ∀ (c : Int) (u : Int × Int),
      H2 (scale2 c u) = scale2 c (H2 u) := by
    intro c u
    rcases u with ⟨x1, x2⟩
    simp only [H2, scale2]
    grind
  rw [hadamard2_involutive]
  rw [hscale, rademacher2_involutive s2 _ h2, hH2scale, hadamard2_involutive]
  rw [hscale, hscale, rademacher2_involutive s1 _ h1]
  rcases x with ⟨x1, x2⟩
  simp only [scale2]
  grind

/-- Exact 2D inner product preservation (scaled isometry) of Klartag-Hadamard mixing. -/
theorem klartag_mix2_dot (s1 s2 u v : Int × Int)
    (h1 : IsSign2 s1) (h2 : IsSign2 s2) :
    dot2 (mix2 s1 s2 u) (mix2 s1 s2 v) = 4 * dot2 u v := by
  unfold mix2
  rw [hadamard2_dot_preserve]
  rw [rademacher2_dot_preserve s2 _ _ h2]
  rw [hadamard2_dot_preserve]
  rw [rademacher2_dot_preserve s1 _ _ h1]
  omega

/-- Binary tree of depth `k` representing a vector of length `2^k` over `Int`. -/
inductive Vec : Nat → Type where
  | leaf : Int → Vec 0
  | node : {k : Nat} → Vec k → Vec k → Vec (k + 1)
  deriving DecidableEq, Repr

/-- Zero vector of dimension `2^k`. -/
def vecZero : (k : Nat) → Vec k
  | 0 => .leaf 0
  | k + 1 => .node (vecZero k) (vecZero k)

/-- Pointwise addition on `Vec k`. -/
def vecAdd : {k : Nat} → Vec k → Vec k → Vec k
  | 0, .leaf a, .leaf b => .leaf (a + b)
  | _ + 1, .node l1 r1, .node l2 r2 => .node (vecAdd l1 l2) (vecAdd r1 r2)

/-- Pointwise subtraction on `Vec k`. -/
def vecSub : {k : Nat} → Vec k → Vec k → Vec k
  | 0, .leaf a, .leaf b => .leaf (a - b)
  | _ + 1, .node l1 r1, .node l2 r2 => .node (vecSub l1 l2) (vecSub r1 r2)

/-- Scalar multiplication on `Vec k`. -/
def vecScale : {k : Nat} → Int → Vec k → Vec k
  | 0, c, .leaf a => .leaf (c * a)
  | _ + 1, c, .node l r => .node (vecScale c l) (vecScale c r)

/-- Pointwise (Hadamard) multiplication on `Vec k`. -/
def vecMul : {k : Nat} → Vec k → Vec k → Vec k
  | 0, .leaf a, .leaf b => .leaf (a * b)
  | _ + 1, .node l1 r1, .node l2 r2 => .node (vecMul l1 l2) (vecMul r1 r2)

/-- Inner product on `Vec k`. -/
def dot : {k : Nat} → Vec k → Vec k → Int
  | 0, .leaf a, .leaf b => a * b
  | _ + 1, .node l1 r1, .node l2 r2 => dot l1 l2 + dot r1 r2

/-- Squared Euclidean norm on `Vec k`. -/
def normSq {k : Nat} (v : Vec k) : Int :=
  dot v v

/-- Predicate asserting every coordinate of `s : Vec k` is a Rademacher sign (`±1`). -/
def IsSign : {k : Nat} → Vec k → Prop
  | 0, .leaf a => a * a = 1
  | _ + 1, .node l r => IsSign l ∧ IsSign r

/-- Radix-2 Hadamard butterfly lifting two depth-`k` subvectors into depth `k + 1`. -/
def fwhtStep {k : Nat} (l r : Vec k) : Vec (k + 1) :=
  .node (vecAdd l r) (vecSub l r)

/-- Recursive unnormalized Fast Walsh-Hadamard Transform (FWHT) on `Vec k`. -/
def fwht : (k : Nat) → Vec k → Vec k
  | 0, .leaf a => .leaf a
  | k + 1, .node l r => fwhtStep (fwht k l) (fwht k r)

/-- Global two-stage Klartag-Hadamard mixing on `Vec k`. -/
def mix (k : Nat) (s1 s2 x : Vec k) : Vec k :=
  fwht k (vecMul s2 (fwht k (vecMul s1 x)))

/-- Exact inverse two-stage Klartag-Hadamard unmixing on `Vec k`. -/
def unmix (k : Nat) (s1 s2 y : Vec k) : Vec k :=
  vecMul s1 (fwht k (vecMul s2 (fwht k y)))

-- Algebraic helper lemmas for `Vec k`

theorem vecAdd_zero_left : {k : Nat} → (x : Vec k) → vecAdd (vecZero k) x = x
  | 0, .leaf _ => by simp [vecZero, vecAdd]
  | _ + 1, .node l r => by simp [vecZero, vecAdd, vecAdd_zero_left l, vecAdd_zero_left r]

theorem vecAdd_zero_right : {k : Nat} → (x : Vec k) → vecAdd x (vecZero k) = x
  | 0, .leaf _ => by simp [vecZero, vecAdd]
  | _ + 1, .node l r => by simp [vecZero, vecAdd, vecAdd_zero_right l, vecAdd_zero_right r]

theorem vecAdd_comm : {k : Nat} → (x y : Vec k) → vecAdd x y = vecAdd y x
  | 0, .leaf a, .leaf b => by simp [vecAdd, Int.add_comm]
  | _ + 1, .node l1 r1, .node l2 r2 => by simp [vecAdd, vecAdd_comm l1 l2, vecAdd_comm r1 r2]

theorem vecAdd_assoc : {k : Nat} → (x y z : Vec k) →
    vecAdd (vecAdd x y) z = vecAdd x (vecAdd y z)
  | 0, .leaf a, .leaf b, .leaf c => by simp [vecAdd, Int.add_assoc]
  | _ + 1, .node l1 r1, .node l2 r2, .node l3 r3 => by
      simp [vecAdd, vecAdd_assoc l1 l2 l3, vecAdd_assoc r1 r2 r3]

theorem vecAdd_sub_distrib : {k : Nat} → (a b c d : Vec k) →
    vecAdd (vecSub a b) (vecSub c d) = vecSub (vecAdd a c) (vecAdd b d)
  | 0, .leaf a, .leaf b, .leaf c, .leaf d => by simp [vecAdd, vecSub]; omega
  | _ + 1, .node a1 a2, .node b1 b2, .node c1 c2, .node d1 d2 => by
      simp [vecAdd, vecSub, vecAdd_sub_distrib a1 b1 c1 d1, vecAdd_sub_distrib a2 b2 c2 d2]

theorem vecSub_add_distrib : {k : Nat} → (a b c d : Vec k) →
    vecSub (vecAdd a b) (vecAdd c d) = vecAdd (vecSub a c) (vecSub b d)
  | 0, .leaf a, .leaf b, .leaf c, .leaf d => by simp [vecAdd, vecSub]; omega
  | _ + 1, .node a1 a2, .node b1 b2, .node c1 c2, .node d1 d2 => by
      simp [vecAdd, vecSub, vecSub_add_distrib a1 b1 c1 d1, vecSub_add_distrib a2 b2 c2 d2]

theorem vecSub_sub_distrib : {k : Nat} → (a b c d : Vec k) →
    vecSub (vecSub a b) (vecSub c d) = vecSub (vecSub a c) (vecSub b d)
  | 0, .leaf a, .leaf b, .leaf c, .leaf d => by simp [vecSub]; omega
  | _ + 1, .node a1 a2, .node b1 b2, .node c1 c2, .node d1 d2 => by
      simp [vecSub, vecSub_sub_distrib a1 b1 c1 d1, vecSub_sub_distrib a2 b2 c2 d2]

theorem vecScale_one : {k : Nat} → (x : Vec k) → vecScale 1 x = x
  | 0, .leaf _ => by simp [vecScale]
  | _ + 1, .node l r => by simp [vecScale, vecScale_one l, vecScale_one r]

theorem vecScale_zero : {k : Nat} → (x : Vec k) → vecScale 0 x = vecZero k
  | 0, .leaf _ => by simp [vecScale, vecZero]
  | _ + 1, .node l r => by simp [vecScale, vecZero, vecScale_zero l, vecScale_zero r]

theorem vecScale_mul : {k : Nat} → (a b : Int) → (x : Vec k) →
    vecScale a (vecScale b x) = vecScale (a * b) x
  | 0, a, b, .leaf c => by simp [vecScale, Int.mul_assoc]
  | _ + 1, a, b, .node l r => by simp [vecScale, vecScale_mul a b l, vecScale_mul a b r]

theorem vecScale_add : {k : Nat} → (c : Int) → (x y : Vec k) →
    vecScale c (vecAdd x y) = vecAdd (vecScale c x) (vecScale c y)
  | 0, c, .leaf a, .leaf b => by simp [vecScale, vecAdd, Int.mul_add]
  | _ + 1, c, .node l1 r1, .node l2 r2 => by
      simp [vecScale, vecAdd, vecScale_add c l1 l2, vecScale_add c r1 r2]

theorem vecScale_sub : {k : Nat} → (c : Int) → (x y : Vec k) →
    vecScale c (vecSub x y) = vecSub (vecScale c x) (vecScale c y)
  | 0, c, .leaf a, .leaf b => by simp [vecScale, vecSub, Int.mul_sub]
  | _ + 1, c, .node l1 r1, .node l2 r2 => by
      simp [vecScale, vecSub, vecScale_sub c l1 l2, vecScale_sub c r1 r2]

theorem vecAdd_vecAdd_vecSub : {k : Nat} → (x y : Vec k) →
    vecAdd (vecAdd x y) (vecSub x y) = vecScale 2 x
  | 0, .leaf a, .leaf b => by simp [vecAdd, vecSub, vecScale]; omega
  | _ + 1, .node l1 r1, .node l2 r2 => by
      simp [vecAdd, vecSub, vecScale, vecAdd_vecAdd_vecSub l1 l2, vecAdd_vecAdd_vecSub r1 r2]

theorem vecSub_vecAdd_vecSub : {k : Nat} → (x y : Vec k) →
    vecSub (vecAdd x y) (vecSub x y) = vecScale 2 y
  | 0, .leaf a, .leaf b => by simp [vecAdd, vecSub, vecScale]; omega
  | _ + 1, .node l1 r1, .node l2 r2 => by
      simp [vecAdd, vecSub, vecScale, vecSub_vecAdd_vecSub l1 l2, vecSub_vecAdd_vecSub r1 r2]

theorem vecSub_add_cancel : {k : Nat} → (x y : Vec k) →
    vecSub (vecAdd x y) x = y
  | 0, .leaf a, .leaf b => by simp [vecAdd, vecSub]; omega
  | _ + 1, .node l1 r1, .node l2 r2 => by
      simp [vecAdd, vecSub, vecSub_add_cancel l1 l2, vecSub_add_cancel r1 r2]

theorem vecMul_scale_right : {k : Nat} → (s : Vec k) → (c : Int) → (x : Vec k) →
    vecMul s (vecScale c x) = vecScale c (vecMul s x)
  | 0, .leaf s, c, .leaf x => by simp [vecMul, vecScale]; grind
  | _ + 1, .node sl sr, c, .node xl xr => by
      simp [vecMul, vecScale, vecMul_scale_right sl c xl, vecMul_scale_right sr c xr]

theorem vecMul_involutive : {k : Nat} → (s x : Vec k) → IsSign s →
    vecMul s (vecMul s x) = x
  | 0, .leaf s, .leaf x, hs => by
      simp only [vecMul, IsSign] at *
      rw [← Int.mul_assoc, hs, Int.one_mul]
  | _ + 1, .node sl sr, .node xl xr, hs => by
      simp only [IsSign] at hs
      rcases hs with ⟨hsl, hsr⟩
      simp only [vecMul]
      rw [vecMul_involutive sl xl hsl, vecMul_involutive sr xr hsr]

theorem dot_comm : {k : Nat} → (u v : Vec k) → dot u v = dot v u
  | 0, .leaf a, .leaf b => Int.mul_comm a b
  | _ + 1, .node l1 r1, .node l2 r2 => by simp [dot, dot_comm l1 l2, dot_comm r1 r2]

theorem dot_zero_left : {k : Nat} → (x : Vec k) → dot (vecZero k) x = 0
  | 0, .leaf _ => by simp [vecZero, dot]
  | _ + 1, .node l r => by simp [vecZero, dot, dot_zero_left l, dot_zero_left r]

theorem dot_zero_right : {k : Nat} → (x : Vec k) → dot x (vecZero k) = 0
  | 0, .leaf _ => by simp [vecZero, dot]
  | _ + 1, .node l r => by simp [vecZero, dot, dot_zero_right l, dot_zero_right r]

theorem dot_add_left : {k : Nat} → (x y z : Vec k) →
    dot (vecAdd x y) z = dot x z + dot y z
  | 0, .leaf a, .leaf b, .leaf c => by simp [vecAdd, dot, Int.add_mul]
  | _ + 1, .node l1 r1, .node l2 r2, .node l3 r3 => by
      simp [vecAdd, dot, dot_add_left l1 l2 l3, dot_add_left r1 r2 r3]
      omega

theorem dot_add_right : {k : Nat} → (x y z : Vec k) →
    dot x (vecAdd y z) = dot x y + dot x z
  | 0, .leaf a, .leaf b, .leaf c => by simp [vecAdd, dot, Int.mul_add]
  | _ + 1, .node l1 r1, .node l2 r2, .node l3 r3 => by
      simp [vecAdd, dot, dot_add_right l1 l2 l3, dot_add_right r1 r2 r3]
      omega

theorem dot_sub_left : {k : Nat} → (x y z : Vec k) →
    dot (vecSub x y) z = dot x z - dot y z
  | 0, .leaf a, .leaf b, .leaf c => by simp [vecSub, dot, Int.sub_mul]
  | _ + 1, .node l1 r1, .node l2 r2, .node l3 r3 => by
      simp [vecSub, dot, dot_sub_left l1 l2 l3, dot_sub_left r1 r2 r3]
      omega

theorem dot_sub_right : {k : Nat} → (x y z : Vec k) →
    dot x (vecSub y z) = dot x y - dot x z
  | 0, .leaf a, .leaf b, .leaf c => by simp [vecSub, dot, Int.mul_sub]
  | _ + 1, .node l1 r1, .node l2 r2, .node l3 r3 => by
      simp [vecSub, dot, dot_sub_right l1 l2 l3, dot_sub_right r1 r2 r3]
      omega

theorem dot_scale_left : {k : Nat} → (c : Int) → (u v : Vec k) →
    dot (vecScale c u) v = c * dot u v
  | 0, c, .leaf a, .leaf b => by simp [vecScale, dot, Int.mul_assoc]
  | _ + 1, c, .node l1 r1, .node l2 r2 => by
      simp [vecScale, dot, dot_scale_left c l1 l2, dot_scale_left c r1 r2, Int.mul_add]

theorem dot_scale_right : {k : Nat} → (c : Int) → (u v : Vec k) →
    dot u (vecScale c v) = c * dot u v
  | 0, c, .leaf a, .leaf b => by simp [vecScale, dot]; grind
  | _ + 1, c, .node l1 r1, .node l2 r2 => by
      simp [vecScale, dot, dot_scale_right c l1 l2, dot_scale_right c r1 r2, Int.mul_add]

theorem dot_vecMul_sign : {k : Nat} → (s u v : Vec k) → IsSign s →
    dot (vecMul s u) (vecMul s v) = dot u v
  | 0, .leaf s, .leaf u, .leaf v, hs => by
      simp only [vecMul, dot, IsSign] at *
      have h : (s * u) * (s * v) = (s * s) * (u * v) := by grind
      rw [h, hs, Int.one_mul]
  | _ + 1, .node sl sr, .node ul ur, .node vl vr, hs => by
      simp only [IsSign] at hs
      rcases hs with ⟨hsl, hsr⟩
      simp only [vecMul, dot]
      rw [dot_vecMul_sign sl ul vl hsl, dot_vecMul_sign sr ur vr hsr]

theorem int_sq_nonneg (a : Int) : 0 ≤ a * a := by
  rcases Int.le_total 0 a with ha | ha
  · exact Int.mul_nonneg ha ha
  · have hneg : 0 ≤ -a := Int.neg_nonneg.mpr ha
    have hsq : a * a = (-a) * (-a) := by grind
    rw [hsq]
    exact Int.mul_nonneg hneg hneg

theorem normSq_nonneg : {k : Nat} → (v : Vec k) → 0 ≤ normSq v
  | 0, .leaf a => by
      simp only [normSq, dot]
      exact int_sq_nonneg a
  | _ + 1, .node l r => by
      simp only [normSq, dot]
      have hl : 0 ≤ dot l l := normSq_nonneg l
      have hr : 0 ≤ dot r r := normSq_nonneg r
      omega

theorem fwht_add : (k : Nat) → (x y : Vec k) →
    fwht k (vecAdd x y) = vecAdd (fwht k x) (fwht k y)
  | 0, .leaf _, .leaf _ => by simp [fwht, vecAdd]
  | k + 1, .node l1 r1, .node l2 r2 => by
      simp only [vecAdd, fwht, fwhtStep]
      rw [fwht_add k l1 l2, fwht_add k r1 r2]
      congr 1
      · rw [vecAdd_assoc, vecAdd_assoc]
        congr 1
        rw [← vecAdd_assoc (fwht k l2), vecAdd_comm (fwht k l2) (fwht k r1), vecAdd_assoc]
      · rw [vecSub_add_distrib]

theorem fwht_sub : (k : Nat) → (x y : Vec k) →
    fwht k (vecSub x y) = vecSub (fwht k x) (fwht k y)
  | 0, .leaf _, .leaf _ => by simp [fwht, vecSub]
  | k + 1, .node l1 r1, .node l2 r2 => by
      simp only [vecSub, fwht, fwhtStep]
      rw [fwht_sub k l1 l2, fwht_sub k r1 r2]
      congr 1
      · rw [vecAdd_sub_distrib]
      · rw [vecSub_sub_distrib]

theorem fwht_scale : (k : Nat) → (c : Int) → (x : Vec k) →
    fwht k (vecScale c x) = vecScale c (fwht k x)
  | 0, _, .leaf _ => by simp [fwht, vecScale]
  | k + 1, c, .node l r => by
      simp only [vecScale, fwht, fwhtStep]
      rw [fwht_scale k c l, fwht_scale k c r, vecScale_add, vecScale_sub]

theorem pow2_succ_int (k : Nat) : (2 : Int) ^ (k + 1) = 2 * ((2 : Int) ^ k) := by
  rw [Int.pow_succ, Int.mul_comm]

theorem pow2_sq_eq_pow4 (k : Nat) : (2 : Int) ^ k * (2 : Int) ^ k = (4 : Int) ^ k := by
  induction k with
  | zero => simp
  | succ k ih =>
      rw [Int.pow_succ, Int.pow_succ]
      calc
        ((2 : Int) ^ k * 2) * ((2 : Int) ^ k * 2)
            = ((2 : Int) ^ k * (2 : Int) ^ k) * 4 := by grind
        _ = (4 : Int) ^ k * 4 := by rw [ih]

/-- Exact involutivity of the `2^k`-dimensional FWHT for all `k ∈ ℕ`:
    `fwht k (fwht k x) = (2^k) • x`. -/
theorem fwht_involutive : (k : Nat) → (x : Vec k) →
    fwht k (fwht k x) = vecScale ((2 : Int) ^ k) x
  | 0, .leaf a => by
      simp [fwht, vecScale]
  | k + 1, .node l r => by
      simp only [fwht, fwhtStep]
      rw [fwht_add k (fwht k l) (fwht k r), fwht_sub k (fwht k l) (fwht k r)]
      rw [fwht_involutive k l, fwht_involutive k r]
      simp only [← vecScale_add, ← vecScale_sub]
      rw [vecAdd_vecAdd_vecSub, vecSub_vecAdd_vecSub]
      rw [vecScale_mul, vecScale_mul]
      rw [← Int.pow_succ]
      rfl

/-- Exact inner product preservation (Parseval/Plancherel) of FWHT for all `k ∈ ℕ`:
    `dot (fwht k u) (fwht k v) = (2^k) * dot u v`. -/
theorem fwht_dot_preserve : (k : Nat) → (u v : Vec k) →
    dot (fwht k u) (fwht k v) = (2 : Int) ^ k * dot u v
  | 0, .leaf a, .leaf b => by
      simp [fwht, dot]
  | k + 1, .node l1 r1, .node l2 r2 => by
      simp only [fwht, fwhtStep, dot]
      rw [dot_add_left, dot_add_right, dot_add_right]
      rw [dot_sub_left, dot_sub_right, dot_sub_right]
      rw [fwht_dot_preserve k l1 l2, fwht_dot_preserve k r1 r2]
      rw [pow2_succ_int k]
      grind

/-- Exact invertibility of global two-stage Klartag-Hadamard mixing for all `k ∈ ℕ`:
    `unmix k s1 s2 (mix k s1 s2 x) = (4^k) • x`. -/
theorem klartag_mix_inverse (k : Nat) (s1 s2 x : Vec k)
    (h1 : IsSign s1) (h2 : IsSign s2) :
    unmix k s1 s2 (mix k s1 s2 x) = vecScale ((4 : Int) ^ k) x := by
  unfold unmix mix
  rw [fwht_involutive k]
  rw [vecMul_scale_right, vecMul_involutive s2 _ h2]
  rw [fwht_scale k ((2 : Int) ^ k)]
  rw [fwht_involutive k]
  rw [vecScale_mul]
  rw [vecMul_scale_right, vecMul_involutive s1 _ h1]
  rw [pow2_sq_eq_pow4 k]

/-- Exact isometry (scaled inner product preservation) of Klartag-Hadamard mixing
    for all `k ∈ ℕ`: `dot (mix k s1 s2 u) (mix k s1 s2 v) = (4^k) * dot u v`. -/
theorem klartag_mix_isometry (k : Nat) (s1 s2 u v : Vec k)
    (h1 : IsSign s1) (h2 : IsSign s2) :
    dot (mix k s1 s2 u) (mix k s1 s2 v) = (4 : Int) ^ k * dot u v := by
  unfold mix
  rw [fwht_dot_preserve k]
  rw [dot_vecMul_sign s2 _ _ h2]
  rw [fwht_dot_preserve k]
  rw [dot_vecMul_sign s1 _ _ h1]
  rw [← Int.mul_assoc, pow2_sq_eq_pow4 k]

/-! ## Section 2: Exact Zero Cross-Talk for Orthogonal Subspace Carving (OSC) -/

/-- The 4 carved orthogonal roles in an OSC word vector. -/
inductive OSCRole where
  | root
  | prefix_
  | suffix
  | meta_
  deriving DecidableEq, Repr

/-- Pack 4 disjoint `2^k`-dim slot vectors `(root, prefix, suffix, meta)` into
    a single `2^(k+2)`-dim vector before global Klartag-Hadamard mixing. -/
def oscPack {k : Nat} (r p s m : Vec k) : Vec (k + 2) :=
  .node (.node r p) (.node s m)

/-- Direct slot projector on `Vec (k + 2)`. -/
def oscSlot {k : Nat} : OSCRole → Vec (k + 2) → Vec k
  | .root, .node (.node r _) (.node _ _) => r
  | .prefix_, .node (.node _ p) (.node _ _) => p
  | .suffix, .node (.node _ _) (.node s _) => s
  | .meta_, .node (.node _ _) (.node _ m) => m

/-- Embed a single `2^k`-dim payload into the chosen carved slot, zeroing all others. -/
def oscEmbedSlot {k : Nat} (role : OSCRole) (v : Vec k) : Vec (k + 2) :=
  match role with
  | .root => oscPack v (vecZero k) (vecZero k) (vecZero k)
  | .prefix_ => oscPack (vecZero k) v (vecZero k) (vecZero k)
  | .suffix => oscPack (vecZero k) (vecZero k) v (vecZero k)
  | .meta_ => oscPack (vecZero k) (vecZero k) (vecZero k) v

/-- Compose a 4-slot OSC word vector by packing the 4 orthogonal subspaces and
    applying global two-stage Klartag-Hadamard mixing. -/
def oscCompose {k : Nat} (s1 s2 : Vec (k + 2)) (r p s m : Vec k) : Vec (k + 2) :=
  mix (k + 2) s1 s2 (oscPack r p s m)

/-- Extract a carved slot from a composed OSC word vector by global unmixing
    followed by subspace projection. -/
def oscExtractSlot {k : Nat} (role : OSCRole) (s1 s2 y : Vec (k + 2)) : Vec k :=
  oscSlot role (unmix (k + 2) s1 s2 y)

theorem oscSlot_vecScale {k : Nat} (role : OSCRole) (c : Int) (v : Vec (k + 2)) :
    oscSlot role (vecScale c v) = vecScale c (oscSlot role v) := by
  cases v with
  | node a b =>
      cases a with
      | node r p =>
          cases b with
          | node s m =>
              cases role <;> rfl

/-- Exact zero cross-talk for any slot `role` in `OSCRole`: extracting `role`
    from `oscCompose` recovers that exact slot scaled by `4^(k+2)`. -/
theorem osc_zero_crosstalk {k : Nat} (role : OSCRole)
    (s1 s2 : Vec (k + 2)) (h1 : IsSign s1) (h2 : IsSign s2)
    (r p s m : Vec k) :
    oscExtractSlot role s1 s2 (oscCompose s1 s2 r p s m) =
      vecScale ((4 : Int) ^ (k + 2)) (oscSlot role (oscPack r p s m)) := by
  unfold oscExtractSlot oscCompose
  rw [klartag_mix_inverse (k + 2) s1 s2 (oscPack r p s m) h1 h2]
  rw [oscSlot_vecScale]

/-- Exact zero cross-talk for the `root` slot: zero contribution from `prefix`, `suffix`, `meta`. -/
theorem osc_zero_crosstalk_root {k : Nat}
    (s1 s2 : Vec (k + 2)) (h1 : IsSign s1) (h2 : IsSign s2)
    (r p s m : Vec k) :
    oscExtractSlot .root s1 s2 (oscCompose s1 s2 r p s m) =
      vecScale ((4 : Int) ^ (k + 2)) r := by
  simpa [oscSlot, oscPack] using osc_zero_crosstalk .root s1 s2 h1 h2 r p s m

/-- Exact zero cross-talk for the `prefix` slot: zero contribution from `root`, `suffix`, `meta`. -/
theorem osc_zero_crosstalk_prefix {k : Nat}
    (s1 s2 : Vec (k + 2)) (h1 : IsSign s1) (h2 : IsSign s2)
    (r p s m : Vec k) :
    oscExtractSlot .prefix_ s1 s2 (oscCompose s1 s2 r p s m) =
      vecScale ((4 : Int) ^ (k + 2)) p := by
  simpa [oscSlot, oscPack] using osc_zero_crosstalk .prefix_ s1 s2 h1 h2 r p s m

/-- Exact zero cross-talk for the `suffix` slot: zero contribution from `root`, `prefix`, `meta`. -/
theorem osc_zero_crosstalk_suffix {k : Nat}
    (s1 s2 : Vec (k + 2)) (h1 : IsSign s1) (h2 : IsSign s2)
    (r p s m : Vec k) :
    oscExtractSlot .suffix s1 s2 (oscCompose s1 s2 r p s m) =
      vecScale ((4 : Int) ^ (k + 2)) s := by
  simpa [oscSlot, oscPack] using osc_zero_crosstalk .suffix s1 s2 h1 h2 r p s m

/-- Exact zero cross-talk for the `meta` slot: zero contribution from `root`, `prefix`, `suffix`. -/
theorem osc_zero_crosstalk_meta {k : Nat}
    (s1 s2 : Vec (k + 2)) (h1 : IsSign s1) (h2 : IsSign s2)
    (r p s m : Vec k) :
    oscExtractSlot .meta_ s1 s2 (oscCompose s1 s2 r p s m) =
      vecScale ((4 : Int) ^ (k + 2)) m := by
  simpa [oscSlot, oscPack] using osc_zero_crosstalk .meta_ s1 s2 h1 h2 r p s m

/-- Exact compositional similarity decomposition of two composed OSC word vectors. -/
theorem osc_slot_dot_additive {k : Nat}
    (s1 s2 : Vec (k + 2)) (h1 : IsSign s1) (h2 : IsSign s2)
    (r1 p1 s1' m1 r2 p2 s2' m2 : Vec k) :
    dot (oscCompose s1 s2 r1 p1 s1' m1) (oscCompose s1 s2 r2 p2 s2' m2) =
      (4 : Int) ^ (k + 2) * (dot r1 r2 + dot p1 p2 + dot s1' s2' + dot m1 m2) := by
  unfold oscCompose
  rw [klartag_mix_isometry (k + 2) s1 s2 _ _ h1 h2]
  simp only [oscPack, dot, Int.add_assoc]

/-- Any two distinct OSC slot subspaces remain strictly orthogonal (`dot = 0`)
    after global Klartag-Hadamard mixing. -/
theorem osc_roles_orthogonal {k : Nat}
    (s1 s2 : Vec (k + 2)) (h1 : IsSign s1) (h2 : IsSign s2)
    (role1 role2 : OSCRole) (hne : role1 ≠ role2)
    (u v : Vec k) :
    dot (mix (k + 2) s1 s2 (oscEmbedSlot role1 u))
        (mix (k + 2) s1 s2 (oscEmbedSlot role2 v)) = 0 := by
  rw [klartag_mix_isometry (k + 2) s1 s2 _ _ h1 h2]
  have hzero : dot (oscEmbedSlot role1 u) (oscEmbedSlot role2 v) = 0 := by
    cases role1 <;> cases role2 <;>
      first
      | exact absurd rfl hne
      | (simp [oscEmbedSlot, oscPack, dot, dot_zero_left, dot_zero_right])
  rw [hzero, Int.mul_zero]

/-! ## Section 3: Non-Commutative SU(2) Quaternion `GHRR` Binding Laws -/

/-- Integer-coordinate quaternion `(w, x, y, z)`. -/
@[ext]
structure Quat where
  w : Int
  x : Int
  y : Int
  z : Int
  deriving DecidableEq, Repr

/-- Hamilton quaternion product. -/
def qMul (p q : Quat) : Quat :=
  { w := p.w * q.w - p.x * q.x - p.y * q.y - p.z * q.z
    x := p.w * q.x + p.x * q.w + p.y * q.z - p.z * q.y
    y := p.w * q.y - p.x * q.z + p.y * q.w + p.z * q.x
    z := p.w * q.z + p.x * q.y - p.y * q.x + p.z * q.w }

/-- Quaternion conjugate `q^* = (w, -x, -y, -z)`. -/
def qConj (q : Quat) : Quat :=
  { w := q.w, x := -q.x, y := -q.y, z := -q.z }

/-- Squared Euclidean quaternion norm `‖q‖² = w² + x² + y² + z²`. -/
def qNormSq (q : Quat) : Int :=
  q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z

/-- Scalar multiplication of a quaternion. -/
def qScale (c : Int) (q : Quat) : Quat :=
  { w := c * q.w, x := c * q.x, y := c * q.y, z := c * q.z }

/-- Euler's four-square identity: `‖p q‖² = ‖p‖² ‖q‖²`.
    Guarantees unit quaternions (`‖q‖² = 1`) never suffer spectral collapse
    under arbitrary-length binding chains. -/
theorem quat_norm_mul (p q : Quat) :
    qNormSq (qMul p q) = qNormSq p * qNormSq q := by
  rcases p with ⟨w1, x1, y1, z1⟩
  rcases q with ⟨w2, x2, y2, z2⟩
  simp only [qNormSq, qMul]
  grind

/-- Exact right-unbinding identity: `(a ⊗ b) ⊗ b^* = ‖b‖² • a`. -/
theorem quat_right_inverse (a b : Quat) :
    qMul (qMul a b) (qConj b) = qScale (qNormSq b) a := by
  rcases a with ⟨w1, x1, y1, z1⟩
  rcases b with ⟨w2, x2, y2, z2⟩
  simp only [qMul, qConj, qScale, qNormSq]
  ext <;> grind

/-- Exact lossless unit-quaternion `ghrr_unbind(ghrr_bind(a, b), b) = a`. -/
theorem quat_unit_right_inverse (a b : Quat) (hb : qNormSq b = 1) :
    qMul (qMul a b) (qConj b) = a := by
  rw [quat_right_inverse, hb]
  rcases a with ⟨w, x, y, z⟩
  simp [qScale]

/-- Explicit machine-checked witness of unit-quaternion non-commutativity (`i j ≠ j i`),
    proving order/anagram sensitivity of GHRR binding. -/
theorem quat_noncommutative :
    ∃ a b : Quat, qNormSq a = 1 ∧ qNormSq b = 1 ∧ qMul a b ≠ qMul b a := by
  refine ⟨⟨0, 1, 0, 0⟩, ⟨0, 0, 1, 0⟩, ?_, ?_, ?_⟩ <;> decide

/-- Associativity of the Hamilton quaternion product: `(a ⊗ b) ⊗ c = a ⊗ (b ⊗ c)`. -/
theorem quat_assoc (a b c : Quat) :
    qMul (qMul a b) c = qMul a (qMul b c) := by
  rcases a with ⟨w1, x1, y1, z1⟩
  rcases b with ⟨w2, x2, y2, z2⟩
  rcases c with ⟨w3, x3, y3, z3⟩
  simp only [qMul]
  ext <;> grind

/-! ## Section 4: Exact b-Bit `qFHRR` Modular Phase Group Laws -/

/-- Modular phase-addition binding on `M = 2^b` discrete levels. -/
def qfBind (M a b : Nat) : Nat :=
  (a + b) % M

/-- Modular phase-subtraction unbinding on `M = 2^b` discrete levels. -/
def qfUnbind (M c b : Nat) : Nat :=
  (c + M - (b % M)) % M

/-- Exact lossless modular unbinding for any modulus `M > 0`, `a < M`, and key `b`. -/
theorem qfhr_unbind_exact (M a b : Nat) (hM : 0 < M) (ha : a < M) :
    qfUnbind M (qfBind M a b) b = a := by
  unfold qfUnbind qfBind
  have hbm : b % M < M := Nat.mod_lt b hM
  have hsum : (a + b) % M = (a + (b % M)) % M := by
    rw [Nat.add_mod a b M, Nat.mod_eq_of_lt ha]
  rw [hsum]
  by_cases hlt : a + (b % M) < M
  · rw [Nat.mod_eq_of_lt hlt]
    have hsub : a + (b % M) + M - (b % M) = a + M := by omega
    rw [hsub, Nat.add_mod_right, Nat.mod_eq_of_lt ha]
  · have hge : M ≤ a + (b % M) := by omega
    have hlt2 : a + (b % M) - M < M := by omega
    have hmod : (a + (b % M)) % M = a + (b % M) - M := by
      rw [Nat.mod_eq_sub_mod hge, Nat.mod_eq_of_lt hlt2]
    rw [hmod]
    have hsub : (a + (b % M) - M) + M - (b % M) = a := by omega
    rw [hsub, Nat.mod_eq_of_lt ha]

/-- Commutativity of `qFHRR` modular phase binding. -/
theorem qfhr_bind_comm (M a b : Nat) : qfBind M a b = qfBind M b a := by
  simp [qfBind, Nat.add_comm]

/-- Associativity of `qFHRR` modular phase binding. -/
theorem qfhr_bind_assoc (M a b c : Nat) :
    qfBind M (qfBind M a b) c = qfBind M a (qfBind M b c) := by
  simp only [qfBind]
  rw [Nat.add_mod ((a + b) % M) c M, Nat.mod_mod, ← Nat.add_mod (a + b) c M]
  rw [Nat.add_mod a ((b + c) % M) M, Nat.mod_mod, ← Nat.add_mod a (b + c) M]
  rw [Nat.add_assoc]

/-! ## Section 5: Exact 2x2 Block Rotation Composition & Inverse Laws (RFF Shift Equivariance) -/

/-- Exact integer 2x2 rotation / scaled-orthogonal matrix represented by `(c, s)`. -/
structure Rot2 where
  c : Int
  s : Int
  deriving DecidableEq, Repr

/-- Apply 2x2 block rotation `(c, s)` to `(x, y)`: `(c*x - s*y, s*x + c*y)`. -/
def rotApply (r : Rot2) (v : Int × Int) : Int × Int :=
  (r.c * v.1 - r.s * v.2, r.s * v.1 + r.c * v.2)

/-- Conjugate / inverse 2x2 block rotation `(c, -s)`. -/
def rotInv (r : Rot2) : Rot2 :=
  { c := r.c, s := -r.s }

/-- Composition of two 2x2 block rotations. -/
def rotMul (r1 r2 : Rot2) : Rot2 :=
  { c := r1.c * r2.c - r1.s * r2.s
    s := r1.s * r2.c + r1.c * r2.s }

/-- 2D squared Euclidean norm. -/
def normSq2 (v : Int × Int) : Int :=
  v.1 * v.1 + v.2 * v.2

/-- 2x2 block rotation scales squared norm by `c² + s²` (exact norm preservation for unit `(c, s)`). -/
theorem rot2_norm_preserve (r : Rot2) (v : Int × Int) :
    normSq2 (rotApply r v) = (r.c * r.c + r.s * r.s) * normSq2 v := by
  rcases r with ⟨c, s⟩
  rcases v with ⟨x, y⟩
  simp only [normSq2, rotApply]
  grind

/-- Exact shift invertibility of 2x2 block rotation: `R⁻¹ (R v) = (c² + s²) • v`. -/
theorem rot2_inverse (r : Rot2) (v : Int × Int) :
    rotApply (rotInv r) (rotApply r v) = scale2 (r.c * r.c + r.s * r.s) v := by
  rcases r with ⟨c, s⟩
  rcases v with ⟨x, y⟩
  simp only [rotApply, rotInv, scale2]
  ext <;> grind

/-- Exact shift equivariance / composition law of 2x2 block rotations. -/
theorem rot2_compose (r1 r2 : Rot2) (v : Int × Int) :
    rotApply r1 (rotApply r2 v) = rotApply (rotMul r1 r2) v := by
  rcases r1 with ⟨c1, s1⟩
  rcases r2 with ⟨c2, s2⟩
  rcases v with ⟨x, y⟩
  simp only [rotApply, rotMul]
  ext <;> grind

/-! ## Section 6: Peel-Off Orthogonal Matching Pursuit Residual Reduction Law -/

theorem vecSub_self {k : Nat} (x : Vec k) : vecSub x x = vecZero k := by
  induction k with
  | zero =>
      cases x with
      | leaf a => simp [vecSub, vecZero]
  | succ k ih =>
      cases x with
      | node l r => simp [vecSub, vecZero, ih l, ih r]

theorem vecSub_add_left_cancel {k : Nat} (x y : Vec k) :
    vecSub (vecAdd x y) x = y :=
  vecSub_add_cancel x y

/-- Exact OMP inner product recovery: for orthogonal `u, v` (`dot u v = 0`),
    probing `a • u + b • v` with `u` yields `a * ‖u‖²` with zero interference from `v`. -/
theorem omp_coeff_recovery {k : Nat} (a b : Int) (u v : Vec k)
    (huv : dot u v = 0) :
    dot u (vecAdd (vecScale a u) (vecScale b v)) = a * normSq u := by
  rw [dot_add_right, dot_scale_right, dot_scale_right, huv, Int.mul_zero, Int.add_zero]
  rfl

/-- Exact peel-off identity: subtracting `a • u` from `a • u + b • v` leaves `b • v`. -/
theorem omp_peel_residual {k : Nat} (a b : Int) (u v : Vec k) :
    vecSub (vecAdd (vecScale a u) (vecScale b v)) (vecScale a u) = vecScale b v :=
  vecSub_add_cancel (vecScale a u) (vecScale b v)

/-- Pythagorean energy decomposition for orthogonal basis atoms (`dot u v = 0`). -/
theorem omp_energy_decomposition {k : Nat} (a b : Int) (u v : Vec k)
    (huv : dot u v = 0) :
    normSq (vecAdd (vecScale a u) (vecScale b v)) =
      a * a * normSq u + b * b * normSq v := by
  unfold normSq
  rw [dot_add_left, dot_add_right, dot_add_right]
  rw [dot_scale_left, dot_scale_right]
  rw [dot_scale_left, dot_scale_right, huv]
  rw [dot_scale_left, dot_scale_right, dot_comm v u, huv]
  rw [dot_scale_left, dot_scale_right]
  grind

/-- Exact residual energy drop: peeling `a • u` from `w = a • u + b • v` reduces the
    squared norm by `a² * ‖u‖²`. -/
theorem omp_residual_reduction {k : Nat} (a b : Int) (u v : Vec k)
    (huv : dot u v = 0) :
    normSq (vecSub (vecAdd (vecScale a u) (vecScale b v)) (vecScale a u)) +
        a * a * normSq u =
      normSq (vecAdd (vecScale a u) (vecScale b v)) := by
  rw [omp_peel_residual, omp_energy_decomposition a b u v huv]
  have hnorm : normSq (vecScale b v) = b * b * normSq v := by
    unfold normSq
    rw [dot_scale_left, dot_scale_right, Int.mul_assoc]
  rw [hnorm, Int.add_comm]

/-- Strict monotonic energy decrease during OMP peel-off whenever `a ≠ 0` and `‖u‖² > 0`. -/
theorem omp_residual_strict_decrease {k : Nat} (a b : Int) (u v : Vec k)
    (huv : dot u v = 0) (ha : a ≠ 0) (hu : 0 < normSq u) :
    normSq (vecSub (vecAdd (vecScale a u) (vecScale b v)) (vecScale a u)) <
      normSq (vecAdd (vecScale a u) (vecScale b v)) := by
  rw [← omp_residual_reduction a b u v huv]
  have ha2 : 0 < a * a := by
    rcases Int.lt_trichotomy a 0 with hneg | hzero | hpos
    · have h1 : 0 < -a := Int.neg_pos.mpr hneg
      have h2 : a * a = (-a) * (-a) := by grind
      rw [h2]
      exact Int.mul_pos h1 h1
    · exact absurd hzero ha
    · exact Int.mul_pos hpos hpos
  have hdrop : 0 < a * a * normSq u := Int.mul_pos ha2 hu
  omega

/-! ## Axiom Audit -/

#print axioms hadamard2_involutive
#print axioms hadamard2_dot_preserve
#print axioms rademacher_involutive
#print axioms klartag_mix2_inverse
#print axioms klartag_mix2_dot
#print axioms fwht_involutive
#print axioms fwht_dot_preserve
#print axioms klartag_mix_inverse
#print axioms klartag_mix_isometry
#print axioms osc_zero_crosstalk
#print axioms osc_zero_crosstalk_root
#print axioms osc_zero_crosstalk_prefix
#print axioms osc_zero_crosstalk_suffix
#print axioms osc_zero_crosstalk_meta
#print axioms osc_slot_dot_additive
#print axioms osc_roles_orthogonal
#print axioms quat_norm_mul
#print axioms quat_right_inverse
#print axioms quat_unit_right_inverse
#print axioms quat_noncommutative
#print axioms quat_assoc
#print axioms qfhr_unbind_exact
#print axioms qfhr_bind_comm
#print axioms qfhr_bind_assoc
#print axioms rot2_norm_preserve
#print axioms rot2_inverse
#print axioms rot2_compose
#print axioms omp_coeff_recovery
#print axioms omp_peel_residual
#print axioms omp_energy_decomposition
#print axioms omp_residual_reduction
#print axioms omp_residual_strict_decrease
