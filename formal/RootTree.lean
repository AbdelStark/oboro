import RootStream
import PathReplay

/-! A complete deterministic registration walk consumes both resident
children at every step. No sibling can be supplied by an opening. -/
namespace RootTree
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (key log)
open JointInputs (History)
open RootStream (level call)
open QueryStream (Hash)
open Q44Paths (Nodes Ordered Walk Layer)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {db : History} {hash : Hash} {n i : ℕ} {xs : List Block}

def numbered : ℕ → List Block → Nodes
  | _, [] => []
  | j, b::bs => (j,digest b) :: numbered (j+1) bs

theorem ordered (i : ℕ) (xs : List Block) : Ordered i (numbered i xs) ∧
    (numbered i xs).map Prod.fst = List.range' i xs.length := by
  induction xs generalizing i with
  | nil => exact ⟨.nil,rfl⟩
  | cons b bs ih =>
    rw [numbered,List.map_cons,List.length_cons,List.range'_succ]
    exact ⟨.cons le_rfl (ih _).1,congrArg (List.cons i) (ih _).2⟩

theorem children {xs : List Block} (i : ℕ) (even : xs.length % 2 = 0)
    (seen : log (level hash xs) ⊆ db) :
    Layer OracleAddress.wire db (numbered (2*i) xs) []
      (numbered i ((level hash xs).map Prod.snd)) [] ∧
      2 * (level hash xs).length = xs.length := by
  match xs with
  | [] => exact ⟨.nil,rfl⟩
  | [_] => simp at even
  | a::b::t =>
    rw [RootStream.paired] at seen ⊢
    have tail : log (level hash t) ⊆ db := fun _ h => seen (.tail _ h)
    simp only [List.length_cons] at even
    obtain ⟨rest,size⟩ := children (i+1) (xs := t) (by omega) tail
    rw [numbered,numbered,List.map_cons,numbered]
    rw [show 2*i+1+1 = 2*(i+1) by omega]
    refine ⟨.both ⟨key (PathStream.parent a b), seen (.head _), PathReplay.address a b⟩ rest,?_⟩
    simp only [List.length_cons]
    omega
termination_by xs.length

theorem climbed (width : xs.length = 2^n)
    (seen : log (RootStream.fold hash n xs).2 ⊆ db) :
    Walk OracleAddress.wire db n (numbered 0 xs) []
      (numbered 0 (RootStream.fold hash n xs).1) ∧
    (RootStream.fold hash n xs).2.length + 1 = 2^n := by
  induction n generalizing xs with
  | zero => exact ⟨.zero,rfl⟩
  | succ n ih =>
    rw [Nat.pow_succ] at width
    simp only [RootStream.fold,log,List.map_append,List.append_subset] at seen
    obtain ⟨layer,size⟩ := children (hash := hash) (xs := xs) 0 (by omega) seen.1
    have m : ((level hash xs).map Prod.snd).length = 2^n := by rw [List.length_map];omega
    obtain ⟨walk,cost⟩ := ih m seen.2
    simp only [RootStream.fold,List.length_append]
    refine ⟨.succ layer walk,?_⟩
    rw [Nat.pow_succ]
    omega

theorem leaf {i : ℕ} {h : FieldPrefix.Digest} (vals : ℕ → Block) (start n : ℕ)
    (mem : (i,h) ∈ numbered start ((List.range' start n).map vals)) :
    i ∈ List.range' start n ∧ h = digest (vals i) := by
  induction n generalizing start with
  | zero => simp [numbered] at mem
  | succ n ih =>
    rw [List.range'_succ,List.map_cons,numbered,List.mem_cons] at mem
    rw [List.range'_succ,List.mem_cons]
    rcases mem with e|tail
    · obtain ⟨rfl,rfl⟩ := Prod.mk.inj e
      exact ⟨.inl rfl,rfl⟩
    · have h' := ih _ tail
      exact ⟨.inr h'.1,h'.2⟩

theorem linked {msg : ℕ → ByteArray} {root : Block}
    (valid : (RootStream.build hash n msg).1 = [root])
    (seen : log (RootStream.build hash n msg).2 ⊆ db) :
    (RootStream.build hash n msg).2.length + 1 = 2*2^n ∧
    ∃ ys, (∀ j, j ∈ List.range (2^n) ↔ j ∈ ys.map Prod.fst) ∧
      Ordered 0 ys ∧ (∀ a ∈ ys, a.1 < 2^n) ∧
      (∀ j h, (j,h) ∈ ys → (key (msg j),h) ∈ db) ∧
      Walk OracleAddress.wire db n ys [] [(0,digest root)] := by
  let l := RootStream.leaves hash n msg

  have split : log l ⊆ db ∧ log (RootStream.fold hash n (l.map Prod.snd)).2 ⊆ db := by
    simpa only [RootStream.build,log,List.map_append,List.append_subset] using seen
  have qty : l.length = 2^n := by simp [l,RootStream.leaves]
  have size : (l.map Prod.snd).length = 2^n := by rw [List.length_map,qty]
  obtain ⟨walk,count⟩ := climbed size split.2
  have ids := ordered 0 (l.map Prod.snd)
  rw [size,← List.range_eq_range'] at ids
  refine ⟨?_,numbered 0 (l.map Prod.snd),fun j => by rw [ids.2],ids.1,?_,?_,?_⟩
  · change (l ++ (RootStream.fold hash n (l.map Prod.snd)).2).length + 1 = _
    rw [List.length_append,qty]
    omega
  · intro a ha
    apply List.mem_range.mp
    rw [← ids.2]
    exact List.mem_map_of_mem ha
  · intro j h mem
    simp only [l,RootStream.leaves,List.map_map,List.range_eq_range'] at mem
    obtain ⟨inRange,rfl⟩ := leaf (fun k => hash (msg k)) 0 (2^n) mem
    apply split.1
    simp only [log,l,RootStream.leaves,List.map_map,List.range_eq_range']
    exact List.mem_map.mpr ⟨j,inRange,rfl⟩
  · change (RootStream.fold hash n (l.map Prod.snd)).1 = [root] at valid
    rw [valid] at walk
    exact walk

end
end RootTree
