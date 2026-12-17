import IntegerRne

/-! The other RMS path. Construct the binary64 candidate before
checking its distance from the exact real output. -/
namespace RmsDivision
open RmsGrid IntegerRne
open Bf16Grid (Word value exponent shift)
open ResidualAdd (double)
open DirectBF16 (Fits)
noncomputable section
set_option maxHeartbeats 850000
set_option exponentiation.threshold 1600
set_option maxRecDepth 8192

variable {xs : List Word} {u : FloatBits} {x g : Word} {d m p : ℕ}

def total (xs : List Word) := (RoundedTree.sum (RmsSum.chain (.term 0) xs)).natAbs

def mean (xs : List Word) := ratio (total xs * 2^66) xs.length

def variance (u : FloatBits) (xs : List Word) :=
  double (mean xs + eps u * 2^66)

def divisor (u : FloatBits) (xs : List Word) := root (variance u xs)

def product (x g : Word) := (value x * value g).natAbs

def magnitude (p m : ℕ) := ratio (p*2^412) m

theorem chain (xs : List Word) (v : ℕ) :
    RoundedTree.sum (RmsSum.chain (.term v) xs) =
      (xs.foldl (fun w x => double (w + RmsGrid.sq x)) v : ℕ) := by
  have nc : ∀ (v : ℕ) (t : RoundedTree.Tree), RoundedTree.sum t = (v : ℤ) →
      RoundedTree.sum (RmsSum.chain t xs) = (xs.foldl (fun w x => double (w + RmsGrid.sq x)) v : ℕ) := by
    clear v
    intro v t
    induction xs generalizing t v with
    | nil => simp [RmsSum.chain]
    | cons x xs ih =>
      intro e
      rw [List.foldl_cons]
      apply ih (double (v + RmsGrid.sq x)) (.add t (.term (RmsGrid.sq x)))
      rw [RoundedTree.sum,e,RoundedTree.sum]
      rw [← Nat.cast_add,RoundedTree.fl,ite_eq_right (by omega),Int.natAbs_natCast]
  exact nc _ _ rfl

theorem squares (h : within xs) :
    total xs = xs.foldl (fun w x => double (w + RmsGrid.sq x)) 0 ∧ total xs ≤ 2^538 := by
  have e := chain xs 0
  rw [Nat.cast_zero] at e
  obtain ⟨len,_,mass⟩ := RmsSum.stats (.term 0) xs
  simp only [RoundedTree.height,RoundedTree.mass,abs_zero,zero_add] at len mass
  have q := (RoundedTree.totals _ h.2.1 len.le).1
  have b := (RmsGrid.size llama.1 h).2
  unfold denom at b
  rw [mass,← Int.natCast_natAbs] at q
  exact ⟨by unfold total;rw [e];simp,by unfold total; omega⟩

theorem zeros (n : 0 < d) : ratio 0 d = 0 := by
  have pos : 0 < d * step 0 := Nat.mul_pos n (by unfold step;positivity)
  simp [ratio,BinaryRounding.nearest,BinaryRounding.bump,ne_of_lt pos]

theorem divided (h : within xs) :
    (total xs = 0 ∧ mean xs = 0 ∨ Rounded 1 (total xs * 2^66) xs.length (mean xs)) ∧
    Fits (mean xs) ∧ mean xs ≤ 2^605 := by
  by_cases z : total xs = 0
  · have m : mean xs = 0 := by rw [mean,z,zero_mul,zeros h.1]
    exact ⟨Or.inl ⟨z,m⟩,by simp [m,Fits]⟩
  have big : 2^52 ≤ total xs * 2^66 / xs.length := by
    rw [Nat.le_div_iff_mul_le h.1]
    have := h.2.1
    omega
  have b := (squares h).2
  obtain ⟨f,_,_,l⟩ := ratioBounds h.1 big
  have t := Nat.div_le_self (total xs * 2^66) xs.length
  exact ⟨Or.inr (division h.1 big),f, by unfold mean; omega⟩

theorem spread (a : allowed u) (h : within xs) :
    2^182 ≤ variance u xs ∧ variance u xs < 2^607 := by
  have b := (divided h).2.2
  obtain ⟨_,_,p,_,_,high⟩ := decoded a
  have low : 2^117 ≤ eps u :=
    le_trans (Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : 117 ≤ field u - 1 + 117))
      (Nat.le_mul_of_pos_left _ p)
  have r := RoundedTree.relative (mean xs + eps u * 2^66)
  unfold variance
  omega

theorem rooted (a : allowed u) (h : within xs) :
    Rounded 2 (variance u xs) 1 (divisor u xs) ∧
    Fits (divisor u xs) ∧ 2^90 ≤ divisor u xs ∧ divisor u xs ≤ 2^305 := by
  obtain ⟨p,q⟩ := spread a h
  have low : 2^91 ≤ (variance u xs).sqrt := Nat.le_sqrt.mpr (by omega)
  have high : (variance u xs).sqrt < 2^304 := Nat.sqrt_lt.mpr (by omega)
  have cap : 2^52 ≤ (variance u xs).sqrt := by omega
  obtain ⟨f,_,l,r⟩ := rootBounds cap
  exact ⟨radical cap,f,by unfold divisor; omega,by unfold divisor; omega⟩

theorem quotient (small : p < 2^522) (lo : 2^90 ≤ d) (hi : d ≤ 2^305) :
    (p = 0 ∧ magnitude p d = 0 ∨ Rounded 1 (p * 2^412) d (magnitude p d)) ∧
    Fits (magnitude p d) ∧ magnitude p d < 2^935 := by
  have dp : 0 < d := by omega
  by_cases z : p = 0
  · have e : magnitude p d = 0 := by rw [magnitude,z,zero_mul,zeros dp]
    exact ⟨Or.inl ⟨z,e⟩, by norm_num [e,Fits]⟩
  have cap : 2^52 ≤ p*2^412/d := by rw [Nat.le_div_iff_mul_le dp]; omega
  have v := Nat.div_le_self (p*2^412) d
  obtain ⟨f,_,_,l⟩ := ratioBounds dp cap
  exact ⟨Or.inr (division dp cap),f,by unfold magnitude; omega⟩

end
end RmsDivision
