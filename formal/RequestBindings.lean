import JointFields

/-! Binding OBRQ and the indexed group's request digest to one
public prompt and continuation. -/
namespace RequestBindings
open JointInputs OracleAddress HashDependencies
open ExpansionMasks (octets)
open EmbeddingPaths (Pin pinned)
open JointPrefix (ascii)
open CanonicalPanels (Recorded Anchor)
open FrozenDecoder (Source)
noncomputable section

set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {db : History} {c : Context} {n : ℕ} {bs : List Bool} {ids : List ℕ}

def words (xs : List ℕ) := xs.flatMap u32

def header := ascii "OBRQ" ++ octets [1,0,0,0] ++ u32 512 ++ u32 512

def encode (xs : List ℕ) := header ++ words xs

def read : ℕ → List Bool → Option (List ℕ)
  | 0, l => if l.isEmpty then some [] else none
  | k+1, l =>
    if l.length < 32 then none else
    let token := (BitVec.ofBoolListLE (l.take 32)).toNat
    if token < 128256 then List.cons token <$> read k (l.drop 32) else none

def decode (l : List Bool) :=
  if l.take 128 = header then read 1024 (l.drop 128) else none

theorem size (xs : List ℕ) : (encode xs).length = 128+32*xs.length := by
  have tokens : (words xs).length = 32*xs.length := by
    induction xs with
    | nil => rfl
    | cons h t ih =>
      change (u32 h ++ words t).length = _
      rw [List.length_append,ih,List.length_cons,u32,List.length_ofFn]; omega
  rw [encode,List.length_append,tokens]
  rfl

theorem roundtrip (xs : List ℕ) (valid : ∀ x ∈ xs, x < 128256) :
    read xs.length (words xs) = some xs := by
  induction xs with
  | nil => rfl
  | cons h t ih =>
    have bound := valid h (List.mem_cons_self ..)
    have rest := ih fun x hx => valid x (List.mem_cons_of_mem _ hx)
    change read (t.length+1) (u32 h ++ words t) = _
    have width : (u32 h).length = 32 := List.length_ofFn
    rw [read,ite_eq_right (by rw [List.length_append,width]; omega)]
    have front : (u32 h ++ words t).take 32 = u32 h := by rw [← width,List.take_left]
    have tail : (u32 h ++ words t).drop 32 = words t := by rw [← width,List.drop_left]
    have head : (BitVec.ofBoolListLE (u32 h)).toNat = h :=
      JointFields.number (n := 32) (by omega)
    dsimp only
    rw [front,tail,head,ite_eq_left bound,rest]
    rfl

theorem back (h : bs.length = 32) : u32 (BitVec.ofBoolListLE bs).toNat = bs := by
  unfold u32
  refine List.ext_getElem (by rw [List.length_ofFn,h]) ?_
  intro i _ hi
  rw [List.getElem_ofFn,BitVec.testBit_toNat,BitVec.getLsbD_ofBoolListLE,
    List.getD_eq_getElem?_getD,List.getElem?_eq_getElem hi]
  rfl

theorem consumed (ok : read n bs = some ids) :
    ids.length = n ∧ (∀ x ∈ ids, x < 128256) ∧ bs = words ids := by
  induction n generalizing bs ids with
  | zero =>
    cases bs with
    | nil => cases ok; exact ⟨rfl,by simp,rfl⟩
    | cons h t => cases ok
  | succ n ih =>
    rw [read] at ok
    split at ok
    · cases ok
    rename_i large
    dsimp only at ok
    split at ok
    · rename_i valid
      cases res : read n (bs.drop 32) with
      | none => rw [res] at ok; cases ok
      | some xs =>
        rw [res] at ok
        cases ok
        obtain ⟨len,range,bytes⟩ := ih res
        refine ⟨by rw [List.length_cons,len],?_,?_⟩
        · intro x hx
          rcases List.mem_cons.mp hx with rfl | m
          · exact valid
          · exact range _ m
        · change bs = u32 (BitVec.ofBoolListLE (bs.take 32)).toNat ++ words xs
          rw [back (by rw [List.length_take]; omega),← bytes,List.take_append_drop]
    · cases ok

theorem decoded (ok : decode bs = some ids) :
    ids.length = 1024 ∧ (∀ x ∈ ids, x < 128256) ∧ bs = encode ids := by
  unfold decode at ok
  split at ok
  · rename_i prefixBits
    obtain ⟨len,range,bytes⟩ := consumed ok
    refine ⟨len,range,?_⟩
    rw [encode,← prefixBits,← bytes,List.take_append_drop]
  · cases ok

theorem canonical (size : ids.length = 1024) (valid : ∀ i ∈ ids, i < 128256) :
    decode (encode ids) = some ids := by
  have count : header.length = 128 := by decide +kernel
  have first : (header ++ words ids).take 128 = header := by rw [← count,List.take_left]
  have rest : (header ++ words ids).drop 128 = words ids := by rw [← count,List.drop_left]
  rw [decode,encode,first,ite_eq_left rfl,rest,← size]
  exact roundtrip ids valid

def group (model request : Digest) (i : Fin 32) :=
  ascii "OBORO-llama31-linked-greedy-reply-group-v1" ++
  (List.ofFn model ++ (List.ofFn request ++ u32 i.val))

theorem groupSize (model request : Digest) (index : Fin 32) :
    (group model request index).length = 8*174 := by
  simp only [group,List.length_append,List.length_ofFn,u32]
  decide +kernel

/-- Slot and offset are checked by the registered tile lookup. The
registry and request hashes come from the caller outside the proof. -/
structure Bound (db : History) (c : Context) (model request : Digest)
    (slot offset : Fin (2^32)) (i : Fin 32) (ids : List ℕ) : Prop where
  registry : c.registry = model
  source : c.slot = slot
  position : c.offset = offset
  requestBytes : ∃ bs, Pin db request bs ∧ decode bs = some ids
  requestGroup : Pin db c.request (group model request i)

private theorem num {x y : Fin 32} (bits : u32 x.val = u32 y.val) : x = y := by
  have a : (BitVec.ofBoolListLE (u32 x.val)).toNat = x.val :=
    JointFields.number (n := 32) (by omega)
  have b : (BitVec.ofBoolListLE (u32 y.val)).toNat = y.val :=
    JointFields.number (n := 32) (by omega)
  rw [bits] at a
  exact Fin.ext (a.symm.trans b)

variable {m q m' q' : Digest} {slot off slot' off' : Fin (2^32)}
    {i j : Fin 32} {ys : List ℕ}

theorem unique (safe : ¬ AuthenticatedGraph.Alias db)
    (left : Bound db c m q slot off i ids)
    (right : Bound db c m' q' slot' off' j ys) :
    m = m' ∧ q = q' ∧ slot = slot' ∧ off = off' ∧ i = j ∧ ids = ys := by
  have same := pinned safe left.requestGroup right.requestGroup
  unfold group at same
  obtain ⟨_,both⟩ := List.append_inj same rfl
  obtain ⟨_,tail⟩ := List.append_inj both (by simp only [List.length_ofFn])
  obtain ⟨keys,index⟩ := List.append_inj tail (by simp only [List.length_ofFn])
  have request : q = q' := List.ofFn_injective keys
  refine ⟨left.registry.symm.trans right.registry,request,left.source.symm.trans right.source,
    left.position.symm.trans right.position,num index,?_⟩
  subst q'
  obtain ⟨a,p,h⟩ := left.requestBytes
  obtain ⟨b,t,k⟩ := right.requestBytes
  rw [pinned safe p t,k] at h
  exact (Option.some.inj h).symm

theorem lengths (seen : Bound db c m q slot off i ids) :
    ids.length = 1024 ∧ (∀ t ∈ ids, t < 128256) ∧
    (encode ids).length = 8*4112 ∧ Pin db q (encode ids) := by
  obtain ⟨b,h,k⟩ := seen.requestBytes
  obtain ⟨n,ok,rfl⟩ := decoded k
  exact ⟨n,ok,by rw [size,n],h⟩

theorem shared {s s' : Source} {a a' : Anchor}
    {r : Request} {b b' : Bytes}
    (safe : ¬ AuthenticatedGraph.Alias db)
    (p : Recorded s a db r b) (p' : Recorded s' a' db r b') (small : r.count ≤ 32)
    (left : Bound db p.context m q slot off i ids)
    (right : Bound db p'.context m' q' slot' off' j ys) :
    m = m' ∧ q = q' ∧ slot = slot' ∧ off = off' ∧ i = j ∧ ids = ys := by
  rw [← (JointFields.immutable safe p p' small).1] at right
  exact unique safe left right

/-- No switch on a second pass in the original release event. -/
theorem binding {src : Fin 336 → Source} {route : IndexedParser.SourceId}
    {s s' : Source} {a a' : Anchor}
    {r : Request} {b b' : Bytes}
    (clean : ¬ FrozenRelease.Error src route db)
    (p : Recorded s a db r b) (p' : Recorded s' a' db r b') (small : r.count ≤ 32)
    (left : Bound db p.context m q slot off i ids)
    (right : Bound db p'.context m' q' slot' off' j ys) :
    (b.frame = b'.frame ∧ b.anchor = b'.anchor ∧ b.rows = b'.rows) ∧
    m = m' ∧ q = q' ∧ slot = slot' ∧ off = off' ∧ i = j ∧ ids = ys := by
  have safe : ¬ AuthenticatedGraph.Alias db := fun bad => clean (.inl (.inl bad))
  exact ⟨(JointFields.immutable safe p p' small).2.2,shared safe p p' small left right⟩

end
end RequestBindings
