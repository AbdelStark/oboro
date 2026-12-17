import TensorRows
import ResidualAdd

/-! The seven registered projections of block_rows in singleton replay.
Only the local operators have no matrix queries. -/
namespace ProjectionBlock
open CausalEvaluation (Edge Graph)
open TileMap (Role k total)
open Bf16Grid (Word value negative exponent rounded)
open BinaryRounding (rank finite)
open WeightRows (Files)
open ModelImage (Image gamma)
open TensorRows (project word direct)
open ArchiveReplay (chain)
open FourLayers (bind)
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 800
set_option maxRecDepth 8192

abbrev Vec := List Word
abbrev Layer := Fin 32
abbrev KV := Vec × Vec
abbrev History := List KV

variable {A : Type}

def role (l : Layer) (i : Fin 7) : Role := ⟨7*l.val+i.val,by omega⟩

theorem slots (l : Layer) (i : Fin 7) :
    (role l i).val < 224 ∧ (role l i).val/7 = l.val ∧ (role l i).val%7 = i.val := by
  simp only [role]
  omega

theorem dimensions (l : Layer) (i : Fin 7) :
    k (role l i) = (if i.val = 6 then 14336 else 4096) ∧
    total (role l i) = (if i.val = 1 ∨ i.val = 2 then 1024
      else if i.val = 4 ∨ i.val = 5 then 14336 else 4096) := by
  have a := slots l i
  rw [k,total,a.2.2,ite_eq_right (ne_of_lt a.1)]
  exact ⟨rfl,rfl⟩

theorem inventory (r : Role) :
    r = 224 ∨ ∃! p : Layer × Fin 7, role p.1 p.2 = r := by
  by_cases a : r.val = 224
  · left; apply Fin.ext; exact a
  right
  refine ⟨(⟨r.val/7,by omega⟩,⟨r.val%7,by omega⟩),?_,?_⟩
  · apply Fin.ext; simp only [role]; omega
  · intro p h
    have eq := slots p.1 p.2
    rw [h] at eq
    exact Prod.ext (Fin.ext eq.2.1.symm) (Fin.ext eq.2.2.symm)

def oracle (f : Files) (r : Role) (xs : Vec) : Option Vec :=
  (List.finRange (total r)).mapM fun i => (rounded (direct f r xs i)).map word

theorem projection (f : Files) (r : Role) (xs : Vec) :
    CausalEvaluation.exact (project f r xs) = oracle f r xs := by
  unfold project oracle
  generalize List.finRange (total r) = is
  induction is with
  | nil => rfl
  | cons i is ih =>
    rw [List.map_cons,TensorRows.read,CausalEvaluation.exact,TensorRows.dot,List.mapM_cons]
    cases a : rounded (direct f r xs i) with
    | none => rfl
    | some u =>
      rw [Option.bind_some,bind,ih]
      rfl

/-- An always-rejecting leaf of the partial graph. It contributes no
transcript entry on any successful execution. -/
def overflow : Edge := ⟨0,fun _ => 32639,fun _ => 32639⟩

theorem rejected : overflow.exact = none := by
  change rounded (∑ _ : Fin 1, value 32639 * value 32639) = none
  rw [Fin.sum_univ_one]
  decide

def require [Inhabited A] : Option A → Graph A
  | some a => .finish a
  | none => .ask overflow (fun _ => .finish default)

theorem required [Inhabited A] (a : Option A) :
    CausalEvaluation.exact (require a) = a := by
  cases a with
  | none => rw [require,CausalEvaluation.exact,rejected]; rfl
  | some a => rfl

theorem unreachable {src : Fin 336 → FrozenDecoder.Source} {tape : JointInputs.History}
    {s : ArchiveTape.Session src tape} {b : Fin 5} {e : Edge} {u : ℕ}
    (a : ArchiveTape.Answer s b e u) : e ≠ overflow := by
  intro h
  have bad : e.width = 0 := congrArg Edge.width h
  clear h
  cases a with
  | @intro q g i item j xs u input checked =>
    change (src q).width = 0 at bad
    rw [(s.placed.shape q).bits,TileMap.width] at bad
    split at bad <;> contradiction

def valid (n : ℕ) (xs : Vec) : Option Vec :=
  if xs.length = n ∧ xs.all (fun a => exponent a != 255) then some xs else none

def add (x y : Word) : Option Word :=
  (finite (ResidualAdd.sign x y, rank ((value x + value y).natAbs * 2^133))).map word

def mul (x y : Word) : Option Word :=
  (finite (negative x != negative y, rank ((value x * value y).natAbs))).map word

def zip (op : Word → Word → Option Word) (xs ys : Vec) : Option Vec :=
  if xs.length = ys.length then (xs.zip ys).mapM fun p => op p.1 p.2 else none

/-- Only the pointwise, normalization and attention operations remain parameters.
A block cannot use these to request an additional matrix entry. -/
structure Operators where
  rms : Vec → EmbeddingPaths.Row → Option Vec
  silu : Word → Option Word
  rotate : ℕ → Vec → Option Vec
  attention : Vec → History → Option Vec

def norm (o : Operators) (x : Image) (slot : Fin 65) (state : Vec) := do
  let xs ← valid 4096 state
  let out ← o.rms xs (gamma x slot)
  valid 4096 out

def rotated (o : Operators) (h : History) (v : Vec) : Option Vec :=
  if h.isEmpty then some v else o.rotate h.length v

def attend (o : Operators) (h : History) (q k v : Vec) : Option (Vec × History) := do
  let q' ← rotated o h q
  let k' ← rotated o h k
  let next := h ++ [(k',v)]
  let c ← o.attention q' next
  let ctx ← valid 4096 c
  return (ctx,next)

theorem advance {o : Operators} {h t : History} {q k v c : Vec}
    (ev : attend o h q k v = some (c,t)) :
    t.length = h.length + 1 ∧ ∃ a,
      (if h.isEmpty then some k else o.rotate h.length k) = some a ∧ t = h ++ [(a,v)] := by
  simp only [attend,Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,
    Option.some.injEq,Prod.mk.injEq] at ev
  obtain ⟨_,_,a,p,_,_,_,_,_,rfl⟩ := ev
  exact ⟨by simp, a,p,rfl⟩

def gated (o : Operators) (gate up : Vec) : Option Vec := do
  let gs ← gate.mapM o.silu
  let prod ← zip mul gs up
  valid 14336 prod

def step (o : Operators) (x : Image) (f : Files) (l : Layer) (state : Vec) (h : History) :
    Graph (Vec × History) :=
  chain (require (norm o x ⟨2*l.val,by omega⟩ state)) fun xs =>
  chain (project f (role l 0) xs) fun q =>
  chain (project f (role l 1) xs) fun key =>
  chain (project f (role l 2) xs) fun v =>
  chain (require (attend o h q key v)) fun a =>
  chain (project f (role l 3) a.1) fun out =>
  chain (require (zip add state out)) fun res =>
  chain (require (norm o x ⟨2*l.val+1,by omega⟩ res)) fun post =>
  chain (project f (role l 4) post) fun gate =>
  chain (project f (role l 5) post) fun up =>
  chain (require (gated o gate up)) fun product =>
  chain (project f (role l 6) product) fun down =>
  chain (require (zip add res down)) fun next =>
  .finish (next,a.2)

def run (o : Operators) (x : Image) (f : Files) (l : Layer) (state : Vec) (h : History) :
    Option (Vec × History) := do
  let xs ← norm o x ⟨2*l.val,by omega⟩ state
  let q ← oracle f (role l 0) xs
  let key ← oracle f (role l 1) xs
  let v ← oracle f (role l 2) xs
  let a ← attend o h q key v
  let out ← oracle f (role l 3) a.1
  let res ← zip add state out
  let post ← norm o x ⟨2*l.val+1,by omega⟩ res
  let gate ← oracle f (role l 4) post
  let up ← oracle f (role l 5) post
  let product ← gated o gate up
  let down ← oracle f (role l 6) product
  let next ← zip add res down
  return (next,a.2)

theorem block (o : Operators) (x : Image) (f : Files) (l : Layer) (state : Vec) (h : History) :
    CausalEvaluation.exact (step o x f l state h) = run o x f l state h := by
  simp only [step,run,bind,projection,required,Option.bind_eq_bind]
  rfl

theorem progress {o : Operators} {x : Image} {f : Files} {l : Layer} {a b : Vec}
    {h t : History} (ev : run o x f l a h = some (b,t)) :
    t.length = h.length + 1 ∧ ∃ c, t = h ++ [c] := by
  simp only [run,Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,
    Option.some.injEq,Prod.mk.injEq,Prod.exists] at ev
  obtain ⟨_,_,_,_,_,_,_,_,_,_,att,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,rfl⟩ := ev
  obtain ⟨len,_,_,eq⟩ := advance att
  exact ⟨len,_,eq⟩

def finish (x : Image) (f : Files) (o : Operators) (a : Vec) : Graph Vec :=
  chain (require (norm o x 64 a)) fun out => project f 224 out

theorem logits (x : Image) (f : Files) (o : Operators) (a : Vec) :
    CausalEvaluation.exact (finish x f o a) =
      (norm o x 64 a).bind (oracle f 224) := by
  rw [finish,bind,required]
  simp only [projection]

theorem output {x : Image} {f : Files} {o : Operators} {a b : Vec}
    (ev : CausalEvaluation.exact (finish x f o a) = some b) :
    ∃ ys, norm o x 64 a = some ys ∧ TensorRows.Exact f 224 ys b := by
  rw [finish,bind,required,Option.bind_eq_some_iff] at ev
  obtain ⟨ys,p,q⟩ := ev
  exact ⟨ys,p,TensorRows.output q⟩

end
end ProjectionBlock
