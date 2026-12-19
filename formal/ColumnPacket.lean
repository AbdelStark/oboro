import QueryStream

/-! Recover the column batch passed to the field computation from the
same opening prefix as the checked salted leaves and ordered path. -/
namespace ColumnPacket
open FieldStream (put Block)
open CellStream (Shape)
open QueryStream (Hash Level)
open FoldStream (plan)
open IndexStream (width)
section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192

def emit {m : Nat} (s : Shape) (p : ParcelStream.Parcel m) (words : Array Nat) :=
  (List.finRange m).foldl (fun out i =>
    out ++ put 4 (p.cols i).index ++ CellStream.body s words i.val) (put 4 m)

def read (hash : Hash) (s : Shape) (src : Nat) (k : Fin 4) (xs : List Nat)
    (old : Block) (buf : ByteArray) : Option ByteArray := do
  let (a,_) ← QueryStream.part hash s src k xs buf
  let m := ParcelStream.span s (width k) xs
  let p ← ParcelStream.check s (src+k.val) (width k) old xs
    (buf.extract 0 m) a.path.1 a.path.2
  let words ← CellStream.unpack ((plan xs).length*s.sent) p.payload
  return emit s p words

variable {hash : Hash} {s : Shape} {k : Fin 4} {src : Nat} {xs : List Nat}
    {old : Block} {buf out : ByteArray}

theorem checked (ok : read hash s src k xs old buf = some out) :
    ∃ (a : Level hash) (rest : ByteArray) (p : ParcelStream.Parcel (plan xs).length) (words : Array Nat),
      QueryStream.part hash s src k xs buf = some (a,rest) ∧
      ParcelStream.check s (src+k.val) (width k) old xs
        (buf.extract 0 (ParcelStream.span s (width k) xs)) a.path.1 a.path.2 = some p ∧
      CellStream.unpack ((plan xs).length*s.sent) p.payload = some words ∧
      CellStream.calls s (src+k.val) words p.cols = a.path.1 ∧
      (List.ofFn fun i => ((p.cols i).index,(p.cols i).hash)).map Prod.fst = plan xs ∧
      PathStream.walk (width k) (List.ofFn fun i => ((p.cols i).index,(p.cols i).hash))
        p.todo a.path.2 = some [(0,old)] ∧ out = emit s p words := by
  simp only [read,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨a,rest⟩,got,p,opened,words,seen,eq⟩ := ok
  cases eq
  have check := (ParcelStream.confirmed opened).1
  obtain ⟨_,_,_,v,readWords,path,calls⟩ := CellStream.confirmed check
  cases Option.some.inj (readWords.symm.trans seen)
  have order := (PathStream.consumed path).2
  exact ⟨a,rest,p,_,got,opened,seen,calls,order.1,order.2,rfl⟩

theorem consumed (ok : read hash s src k xs old buf = some out) :
    ∃ (a : Level hash) (rest : ByteArray),
      QueryStream.part hash s src k xs buf = some (a,rest) ∧
      SuffixStream.part s src k old ⟨xs,a.path.1,a.path.2⟩ buf = some rest ∧
      QueryStream.replay hash a.calls = true := by
  obtain ⟨a,rest,_,_,got,opened,_⟩ := checked ok
  refine ⟨a,rest,got,?_,?_⟩
  · simp only [QueryStream.part,bind,Option.bind_eq_some_iff] at got
    obtain ⟨⟨⟩,count,⟨⟩,room,_,_,last⟩ := got
    cases last
    simp only [SuffixStream.part,bind,Option.bind_eq_some_iff]
    exact ⟨⟨⟩,count,⟨⟩,room,_,opened,rfl⟩
  · simp only [Level.calls,Level.path,QueryStream.appended,QueryStream.responses,Bool.and_self]

theorem size (ok : read hash s src k xs old buf = some out) :
    out.size = 4 + (plan xs).length*(4+s.rows*4) := by
  obtain ⟨_,_,p,words,_,_,_,_,_,_,rfl⟩ := checked ok
  suffices h : ∀ (is : List (Fin (plan xs).length)) (b : ByteArray),
      (is.foldl (fun u i => u ++ put 4 (p.cols i).index ++ CellStream.body s words i.val)
        b).size = b.size + is.length*(4+s.rows*4) by
    simpa [emit,FieldStream.put_size] using h (List.finRange (plan xs).length)
      (put 4 (plan xs).length)
  intro is
  induction is with
  | nil => simp
  | cons i is ih =>
    intro b
    rw [List.foldl_cons,ih,ByteArray.size_append,ByteArray.size_append,FieldStream.put_size]
    have body : (CellStream.body s words i.val).size = s.rows * 4 := by
      simp [CellStream.body,ByteArray.size]
    rw [body,List.length_cons,Nat.succ_mul]
    omega

end
end ColumnPacket
