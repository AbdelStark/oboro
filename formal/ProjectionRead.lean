import ProjectionCheck
import DecoderObserved

/-! Each address names one position on a single tile. Recover
the edges and their answers in strictly increasing row order. -/
namespace ProjectionRead
open ArchiveSession (Program)
open ArchiveTape (Session Answer)
open FrozenDecoder (Source Reading ordinal)
open PositionOrder (position width padded)
open TileMap (locate)
open WeightRows (grid row)
open CatalogRows (Live)
open JointInputs (History)
open CausalEvaluation (Edge)
open DecoderObserved (Scan run)
open Bf16Grid (Word)
open QueryStream (Hash)
noncomputable section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

variable {src : Fin 336 → Source} {db : History} {s : Session src db} {b : Fin 5}

structure Request where
  tile : Fin 336
  group : Fin 32
  index : Fin (width group)
  input : List Word

def one (s : Session src db) (a : Request) (r : Reading) (j : ℕ) : Option (Edge × ℕ) :=
  let v := src a.tile
  let t := locate a.tile
  if h : j < 2^((JointPrefix.zeros v.low ++ JointPrefix.zeros v.high).length) ∧ j < v.rows then
    let i : Live v := ⟨⟨j,h.1⟩,h.2⟩
    (ProjectionCheck.read v r j (grid s.x t.role) (CatalogWire.select s.data a.tile)).map
      (fun u => (⟨v.width,row s.files t v i,padded v a.input⟩,u))
  else none

def tile (s : Session src db) (b : Fin 5) (a : Request) : Option (List (Edge × ℕ)) := do
  let r ← (s.panels a.tile)[ordinal (position b a.group a.index)]?
  if r.input.val = JointFields.rowBits a.input then
    (List.range (src a.tile).rows).mapM (one s a r)
  else none

variable {a : Request} {q : Edge × ℕ} {qs : List (Edge × ℕ)}

private theorem fromList {A B : Type} {xs : List A} {ys : List B} {f : A → Option B}
    (ok : xs.mapM f = some ys) {y : B} (mem : y ∈ ys) : ∃ x ∈ xs, f x = some y := by
  obtain ⟨eq,each⟩ := List.forall₂_iff_get.mp (RotaryWords.mapped ok)
  obtain ⟨i,rfl⟩ := List.mem_iff_get.mp mem
  exact ⟨xs.get ⟨i.val,eq.symm ▸ i.isLt⟩,List.get_mem _ _,each _ _ i.isLt⟩

theorem checked (ok : tile s b a = some qs) (mem : q ∈ qs) : Answer s b q.1 q.2 := by
  obtain ⟨item⟩ := ArchiveTape.present s a.tile b a.group a.index
  have look : (s.panels a.tile)[ordinal (position b a.group a.index)]? = some item.reading :=
    (congrArg (fun ys : List Reading => ys[ordinal (position b a.group a.index)]?)
      (s.release a.tile).contents.symm).trans item.atGlobal
  unfold tile at ok
  rw [look] at ok
  simp only [bind,Option.bind] at ok
  split at ok
  · rename_i input
    obtain ⟨j,_,got⟩ := fromList ok mem
    unfold one at got
    dsimp only at got
    split at got
    · rename_i h
      obtain ⟨u,accept,rfl⟩ := Option.map_eq_some_iff.mp got
      exact .intro item ⟨⟨j,h.1⟩,h.2⟩ a.input u input (ProjectionCheck.accepted.mp accept)
    · contradiction
  · contradiction

/-- Successful traversal has all the live rows, without a gap or duplicate. -/
theorem order (ok : tile s b a = some qs) :
    ∃ r, (s.panels a.tile)[ordinal (position b a.group a.index)]? = some r ∧
      r.input.val = JointFields.rowBits a.input ∧
      qs.length = (src a.tile).rows ∧
      ∀ j (h : j < qs.length), one s a r j = some qs[j] := by
  unfold tile at ok
  simp only [bind,Option.bind_eq_some_iff] at ok
  obtain ⟨r,found,pass⟩ := ok
  split at pass
  · rename_i eq
    obtain ⟨len,each⟩ := List.forall₂_iff_get.mp (RotaryWords.mapped pass)
    refine ⟨r,found,eq,by simpa using len.symm,?_⟩
    intro j h
    simpa using each j (len.symm ▸ h) h
  · contradiction

variable {R H : Type} {n : ℕ} {pg : Program s n R H} {hash : Hash}
    {members : List ByteArray} {plan : List Request} {out : Scan R H}

/-- Match the *ordered* questions, not just the list of BF16 results.
The addresses can be supplied by an untrusted scheduler. -/
def scan (pg : Program s n R H) (hash : Hash) (b : Fin 5) (members : List ByteArray)
    (plan : List Request) : Option (Scan R H) := by
  classical
  exact do
    let parts ← plan.mapM (tile s b)
    let out ← run pg hash b members (parts.flatten.map Prod.snd)
    if out.queries = parts.flatten then some out else none

theorem resolved (ok : scan pg hash b members plan = some out) :
    ∃ us, run pg hash b members us = some out ∧ ∀ q ∈ out.queries, Answer s b q.1 q.2 := by
  unfold scan at ok
  simp only [bind,Option.bind_eq_some_iff] at ok
  obtain ⟨parts,ready,result,played,agrees⟩ := ok
  split at agrees
  · rename_i exactOrder
    cases agrees
    refine ⟨_,played,?_⟩
    rw [exactOrder]
    intro x h
    obtain ⟨ys,hy,hx⟩ := List.mem_flatten.mp h
    obtain ⟨a,_,pass⟩ := fromList ready hy
    exact checked pass hx
  · contradiction

end
end ProjectionRead
