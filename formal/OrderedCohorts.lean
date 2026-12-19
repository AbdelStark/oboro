import VisitorMiddle
import PanelDirectory
import WordSlices

/-! The shared challenge stream runs through all the panels before
the verifier partitions work by cohort and joins in launch order. -/
namespace OrderedCohorts
open M31Tower (E16)
open FrozenDecoder (Reading Source table ordinal)
open ReceiverPosition (Record)
open ReceiverDirectory (atPosition)
open CausalEvaluation (Coordinates)
open TableShape (Assignment geometry)
open VisitorMiddle (dot rowDots weighted)
open GroupedPoint (position gamma alpha)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {α β γ : Type}

/-- The first block has `left` elements left to consume.
Every subsequent block has capacity `n+1`. -/
theorem append (n : ℕ) (xs : List α) (left : ℕ) :
    (List.toChunksAux n xs left).1 ++ (List.toChunksAux n xs left).2.flatten = xs := by
  induction xs generalizing left with
  | nil => simp [List.toChunksAux]
  | cons x xs ih =>
    cases left with
    | zero => simpa [List.toChunksAux] using congrArg (List.cons x) (ih n)
    | succ k => simpa [List.toChunksAux] using congrArg (List.cons x) (ih k)

/-- `i` represents `i+1` workers. For a nonempty list the chunk
capacity is one plus the floor of (length minus one) over workers. -/
def chunks (i : Fin 4) (xs : List (List α)) :=
  ((List.toChunksAux ((xs.length - 1) / (i.val + 1)) xs 0).2).map List.flatten

theorem join (i : Fin 4) (xs : List (List α)) :
    (chunks i xs).flatten = xs.flatten := by
  let n := (xs.length - 1) / (i.val + 1)
  have e : (List.toChunksAux n xs 0).1 = [] := by cases xs <;> rfl
  have h := append n xs 0
  rw [e,List.nil_append] at h
  unfold chunks
  rw [← List.flatten_flatten]
  exact congrArg List.flatten h

/-- Assign the next global coefficients to one complete panel. -/
def panels (f : α → β → γ) : List α → List (List β) → List (List γ)
  | _, [] => []
  | xs, p :: ps => List.zipWith f (xs.take p.length) p ::
      panels f (xs.drop p.length) ps

theorem length (f : α → β → γ) (xs : List α) (ps : List (List β)) :
    (panels f xs ps).length = ps.length := by
  induction ps generalizing xs with
  | nil => rfl
  | cons p ps ih => simp [panels,ih]

theorem aligned (f : α → β → γ) (xs : List α) (ps : List (List β))
    (ok : xs.length = ps.flatten.length) :
    (panels f xs ps).flatten = List.zipWith f xs ps.flatten := by
  induction ps generalizing xs with
  | nil => simp [panels]
  | cons p ps ih =>
    rw [List.flatten_cons,List.length_append] at ok
    have front : (xs.take p.length).length = p.length := by rw [List.length_take]; omega
    have rest : (xs.drop p.length).length = ps.flatten.length := by rw [List.length_drop]; omega
    rw [panels,List.flatten_cons,ih _ rest,List.flatten_cons,← List.zipWith_append front,
      List.take_append_drop]

variable {src : Source} {zs : List Reading}
    (b : Coordinates (table src zs))
    (x : Assignment (geometry b.lo b.hi b.pos) 5114)

def product (i : Option (Fin 5114)) (r : Record) :=
  position x i * WordSlices.dot (List.ofFn fun k : Fin 15 =>
    (gamma x (finSuccEquiv 14 k),weighted r (RankedRows.full (alpha x)) k.val))

theorem evaluated : product b x = dot b x := by
  funext i r
  unfold product dot
  rw [(WordSlices.fifteen _).2.2]

def terms (rs : List (List Record)) :=
  panels (fun i r => product b x (finSuccEquiv 5114 i) r) (List.finRange 5115) rs

theorem serial (rs : List Record) (count : rs.length = 5115) :
    List.zipWith (fun i r => dot b x (finSuccEquiv 5114 i) r) (List.finRange 5115) rs =
      rowDots b x rs := by
  have idx : ∀ i : Fin 5115, ordinal (finSuccEquiv 5114 i) = i.val := by
    intro i
    refine Fin.cases ?_ (fun _ => ?_) i <;> rfl
  unfold rowDots
  refine List.ext_getElem (by
    rw [List.length_zipWith,List.length_finRange,count,min_self,List.length_ofFn]) ?_
  intro i hi _
  have live : i < rs.length := (lt_min_iff.mp (List.length_zipWith ▸ hi)).2
  rw [List.getElem_zipWith,List.getElem_finRange,List.getElem_ofFn]
  simp only [atPosition,idx,List.getElem?_eq_getElem live,Option.getD_some]
  rfl

theorem ordered (i : Fin 4) (rs : List (List Record)) (count : rs.flatten.length = 5115) :
    (chunks i (terms b x rs)).flatten = rowDots b x rs.flatten := by
  rw [join,terms,evaluated b x,aligned _ _ _ (by rw [List.length_finRange,count]),
    serial b x _ count]

def total (xs : List E16) := xs.foldl (· + ·) 0

def middle (i : Fin 4) (rs : List (List Record)) :=
  total ((chunks i (terms b x rs)).map total)

theorem partials (i : Fin 4) (rs : List (List Record)) :
    middle b x i rs = ((chunks i (terms b x rs)).map List.sum).sum := by
  have eq : total = List.sum := by funext l; exact List.sum_eq_foldl.symm
  rw [middle,eq]

theorem exactSum (i : Fin 4) (rs : List (List Record)) (count : rs.flatten.length = 5115) :
    middle b x i rs = (rowDots b x rs.flatten).sum := by
  rw [partials,← List.sum_flatten,ordered _ _ i rs count]

abbrev batches (i : Fin 4) (s : Source) (d : PanelStream.Tile) (ps : List PanelStream.Panel) :=
  chunks i (PanelDirectory.groups s (ps.map (PanelMessages.bytes d)))

end
end OrderedCohorts
