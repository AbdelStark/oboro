import WordSlices
import ProductRounds

/-! Indexed coefficient and product-pair checks from the public arithmetic loop. -/
namespace ProductLoop
open M31Tower
open PointGrammar (Words)
section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

def multiply (a b : E16) : E16 :=
  ExtProduct.decode (ExtProduct.encode a * ExtProduct.encode b)

theorem product (a b : E16) : multiply a b = a * b := ExtProduct.product a b

def half (x : E16) : E16 :=
  FieldDraw.join fun i => MersenneWords.half (FieldDraw.split x i).val

theorem halve (x : E16) : half x = x / 2 := by
  rw [eq_div_iff (by decide : (2:E16) ≠ 0),mul_two]
  have add (a b : E16) (i : Fin 16) :
      FieldDraw.split (a+b) i = FieldDraw.split a i + FieldDraw.split b i := by
    fin_cases i <;> rfl
  have eq : FieldDraw.split (half x + half x) = FieldDraw.split x := by
    funext i
    rw [add,half,FieldDraw.unjoin]
    exact (MersenneWords.halve (FieldDraw.split x i)).2
  exact congrArg FieldDraw.join eq

def terms (w z : E16) : List E16 → List (E16 × E16)
  | [] => []
  | a::xs => (a,w) :: terms (multiply w z) z xs

theorem powers {n : ℕ} (q : Fin n → E16) (w z : E16) :
    terms w z (List.ofFn q) = List.ofFn (fun i => (q i,w*z^i.val)) := by
  induction n generalizing w with
  | zero => rfl
  | succ n ih =>
    rw [List.ofFn_succ,terms,List.ofFn_succ,ih,product]
    simp only [Fin.val_zero,pow_zero,mul_one,Fin.val_succ,pow_succ',mul_assoc]

def initial (q : Words) (z : E16) : E16 :=
  WordSlices.dot (terms 1 z (List.ofFn q))

theorem start (q : Words) (z : E16) : initial q z = OpeningWire.start q z := by
  rw [initial,WordSlices.exactDot,powers,List.map_ofFn,List.sum_ofFn]
  simp only [Function.comp_apply,one_mul,OpeningWire.start]

def advance (s a c r : E16) :=
  let b := s-a
  let v := half (c-(b+b)+a)
  a + multiply r (b-a-v + multiply r v)

theorem update (s a c r : E16) :
    advance s a c r = ProductReplay.eval s a c r := by
  simp only [advance,halve,product,ProductReplay.eval]

/-- Keep each checked sum for comparison with the native receiver. -/
def walk (factor terminal : E16) :
    E16 → List (E16 × E16) → List E16 → Option (List E16)
  | s, [], [] => if multiply factor terminal = s then some [s] else none
  | s, (a,c)::ps, r::rs =>
    (walk factor terminal (advance s a c r) ps rs).map (s :: ·)
  | _, _, _ => none

theorem steps (factor terminal s : E16) (ps : List (E16 × E16)) (rs : List E16) :
    (walk factor terminal s ps rs).isSome = true ↔
      ps.length = rs.length ∧
        OpeningReplay.Accepted (OpeningWire.run s ps rs) factor terminal := by
  induction ps generalizing s rs with
  | nil =>
    cases rs with
    | nil =>
      simp only [walk,product,OpeningReplay.Accepted,OpeningWire.run]
      split <;> simp_all [eq_comm]
    | cons => simp [walk]
  | cons pair ps ih =>
    obtain ⟨a,c⟩ := pair
    cases rs with
    | nil => simp [walk]
    | cons r rs =>
      rw [walk,Option.isSome_map,ih,update]
      simp only [OpeningWire.run,List.zip_cons_cons,List.foldl_cons,List.length_cons,Nat.succ.injEq]

def check (p : OpeningWire.Payload) (z : E16) (rs : List E16) (middle factor : E16) :=
  if p.q 14 = middle then
    walk factor p.endValue (initial p.q z) p.pairs rs
  else none

theorem checked (p : OpeningWire.Payload) (z : E16) (rs : List E16) (middle factor : E16) :
    (check p z rs middle factor).isSome = true ↔
    p.q 14 = middle ∧ p.pairs.length = rs.length ∧
      OpeningReplay.Accepted (OpeningWire.run (OpeningWire.start p.q z) p.pairs rs)
        factor p.endValue := by
  unfold check
  split
  · next h => rw [steps,start,and_iff_right h]
  · next h => simp [h]

end
end ProductLoop
