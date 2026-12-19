import EmbeddingWire
import EmbeddingInputs

/-! Obtain exact row authentication and query counts from the public
member parser. Repeated indices each consume their own 18 calls. -/
namespace EmbeddingReplay
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (key log)
open QueryStream (Hash replay)
open EmbeddingPaths (Checked Pin Registered Climb cells)
open EmbeddingWire (Row ascend read batch)
open EmbeddingInputs (shape)
open JointInputs (History)
open RootStream (call)
open ArchiveTape (Session)
noncomputable section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

variable {hash : Hash} {db : History} {i : ℕ} {a root : Block} {bs : List Block}

theorem parents (seen : log (ascend hash i a bs).2 ⊆ db) :
    replay hash (ascend hash i a bs).2 = true ∧
    Climb db i (digest a) (bs.map digest) (digest (ascend hash i a bs).1) := by
  induction bs generalizing i a with
  | nil => exact ⟨rfl,.finish⟩
  | cons b bs ih =>
    let q := EmbeddingWire.parent i a b
    have short : q.size < 2^64 := by
      unfold q EmbeddingWire.parent
      split <;> simp only [PathStream.parent,ByteArray.size_append,
        FieldStream.put_size,a.property,b.property] <;> decide
    have tail : log (ascend hash (i/2) (hash q) bs).2 ⊆ db := fun _ h => seen (.tail _ h)
    obtain ⟨played,next⟩ := ih tail
    refine ⟨?_,.step (t := digest (hash q)) ⟨key q,seen (.head _),?_⟩ next⟩
    · change replay hash ([call hash q] ++ (ascend hash (i/2) (hash q) bs).2) = true
      rw [QueryStream.appended,played,Bool.and_true]
      apply QueryStream.played.mpr
      intro e he
      cases List.mem_singleton.mp he
      exact ⟨short,rfl⟩
    · unfold q EmbeddingWire.parent
      split <;> exact PathReplay.address _ _

theorem leaf (i : ℕ) (s : Block) (r : Row) :
    EmbeddingWire.message i s r =
      RootReplay.message shape 4 (fun _ => s) (fun _ => cells r) i := by
  have eq (z : Fin 65536) : (z.val : M31Tower.F).val = z.val := by
    exact (ZMod.val_natCast M31Tower.p z.val).trans (Nat.mod_eq_of_lt
      (lt_trans z.isLt (by decide : 65536 < M31Tower.p)))
  have arr : RootReplay.values (a := shape) (cells r) =
      Array.ofFn (fun k : Fin 4096 => (r k).val) :=
    congrArg Array.ofFn (funext fun k => eq (r k))
  exact congrArg (RootStream.input (CellReplay.layout shape) 4 i s) arr.symm

theorem rowRead (r : Row) (s : Block) (lt : i < 128256) (width : bs.length = 17)
    (seen : log (call hash (EmbeddingWire.message i s r) ::
      (ascend hash i (call hash (EmbeddingWire.message i s r)).2 bs).2) ⊆ db) :
    replay hash (call hash (EmbeddingWire.message i s r) ::
      (ascend hash i (call hash (EmbeddingWire.message i s r)).2 bs).2) = true ∧
    Checked db (digest (ascend hash i (call hash (EmbeddingWire.message i s r)).2 bs).1) i r := by
  let q := EmbeddingWire.message i s r
  let m := hash q
  have rest : log (ascend hash i m bs).2 ⊆ db := fun _ h => seen (.tail _ h)
  obtain ⟨played,path⟩ := parents rest
  have short : q.size < 2^64 := by
    have tag : "OBORO-VZP1".toUTF8.size = 10 := by decide +kernel
    simp only [q,EmbeddingWire.message,RootStream.input,CellStream.leaf,
      ByteArray.size_append,tag,FieldStream.put_size,s.property]
    have length (xs : Array ℕ) :
        (CellStream.body (RootStream.full ⟨12,1,1,4096⟩) xs 0).size = 16384 := by
      simp only [CellStream.body,ByteArray.size,Array.size_ofFn]
      rfl
    rw [length]
    decide
  refine ⟨?_,lt,digest s,digest m,bs.map digest,by rw [List.length_map,width],
    ⟨key q,seen (.head _),?_⟩,path⟩
  · change replay hash ([call hash q] ++ (ascend hash i m bs).2) = true
    rw [QueryStream.appended,played,Bool.and_true]
    apply QueryStream.played.mpr
    intro e he
    cases List.mem_singleton.mp he
    exact ⟨short,rfl⟩
  · unfold q
    rw [leaf]
    exact CellReplay.address (s := RootStream.full (CellReplay.layout shape)) (k := 0)
      (by decide) shape.depth (RootReplay.restored (a := shape) (cells r))

private def bundle (hash : Hash) (i : Nat) (r : Row) (s : Block) (bs : List Block) :=
  let p := call hash (EmbeddingWire.message i s r)
  let t := ascend hash i p.2 bs
  (t.1,p::t.2)

private theorem arranged (r : Row) (s : Block) (lt : i < 128256) (width : bs.length = 17) :
    log (bundle hash i r s bs).2 ⊆ db →
    replay hash (bundle hash i r s bs).2 = true ∧
    Checked db (digest (bundle hash i r s bs).1) i r :=
  rowRead r s lt width

private theorem eqBundle {b : ByteArray} (h : b.size = 9348) :
    EmbeddingWire.calls hash i b h =
      bundle hash i (EmbeddingWire.words b) (EmbeddingWire.salt b h) (EmbeddingWire.siblings b h) := by
  rfl

private theorem count {b : ByteArray} (h : b.size = 9348) :
    (EmbeddingWire.siblings b h).length = 17 := by
  rw [EmbeddingWire.siblings,List.length_ofFn]

theorem fromCalls {b : ByteArray} (h : b.size = 9348) (lt : i < 128256) :
    log (EmbeddingWire.calls hash i b h).2 ⊆ db →
    replay hash (EmbeddingWire.calls hash i b h).2 = true ∧
    Checked db (digest (EmbeddingWire.calls hash i b h).1) i (EmbeddingWire.words b) := by
  rw [eqBundle]
  exact arranged (hash := hash) (db := db) (i := i) (bs := EmbeddingWire.siblings b h)
    (EmbeddingWire.words b) (EmbeddingWire.salt b h) lt (count h)

theorem accepted {r : Row} {t : Tape} {b : ByteArray}
    (ok : read hash root i b = some (r,t)) (seen : log t ⊆ db) :
    t.length = 18 ∧ replay hash t = true ∧ Checked db (digest root) i r := by
  obtain ⟨h,lt,_,word,hit,result,len⟩ := EmbeddingWire.framed ok
  have auth := fromCalls (hash := hash) (db := db) h lt
  rw [hit,result,← word] at auth
  exact ⟨len,auth seen⟩

theorem many {ids : List ℕ} {parts : List ByteArray} {rs : List Row} {t : Tape}
    (ok : batch hash root ids parts = some (rs,t)) (seen : log t ⊆ db) :
    parts.length = ids.length ∧ t.length = 18 * ids.length ∧ replay hash t = true ∧
    List.Forall₂ (Checked db (digest root)) ids rs := by
  induction ids generalizing parts rs t with
  | nil =>
    cases parts with
    | nil =>
      cases ok
      exact ⟨rfl,rfl,rfl,.nil⟩
    | cons => cases ok
  | cons i ids ih =>
    cases parts with
    | nil => cases ok
    | cons b parts =>
      rw [batch] at ok
      simp only [bind,Option.bind_eq_some_iff] at ok
      obtain ⟨⟨r,c⟩,head,⟨⟨rest,u⟩,tail,eq⟩⟩ := ok
      cases eq
      obtain ⟨one,more⟩ := (QueryReplay.split c u).mp seen
      obtain ⟨n,played,valid⟩ := accepted head one
      obtain ⟨s,m,k,z⟩ := ih tail more
      refine ⟨congrArg Nat.succ s,?_,?_,.cons valid z⟩
      · rw [List.length_append,List.length_cons,n,m,Nat.mul_succ,Nat.add_comm]
      · rw [QueryStream.appended,played,k]
        rfl

theorem reply {src : Fin 336 → FrozenDecoder.Source} (s : Session src db) (j : Fin 5)
    {parts : List ByteArray} {rs : List Row} {t : Tape}
    (ok : batch hash (BarrierChain.block (ModelImage.embeddingRoot s.x))
      (s.tokens j).dropLast parts = some (rs,t))
    (seen : log t ⊆ db) :
    parts.length = 1023 ∧ t.length = 18414 ∧ replay hash t = true ∧
    List.Forall₂ (Checked db (ModelImage.embeddingRoot s.x)) (s.tokens j).dropLast rs := by
  obtain ⟨len,count,played,paths⟩ := many ok seen
  rw [BarrierChain.decoded] at paths
  rw [List.length_dropLast,(ArchiveTape.request s j).1] at len count
  exact ⟨len,count,played,paths⟩

end
end EmbeddingReplay
