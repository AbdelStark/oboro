import MixReplay
import ProductEvents

/-! The ordered field samples themselves supply the indexed mix assignment. -/
namespace MixInputs
open M31Tower (E16)
open GroupedPoint (Challenges)
open FieldStream (Block Tape sample)
open MixStream (Result schedule)
open ProductEvents (word)
section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

def scan : List ByteArray → Block → ℕ → Tape → Option (List E16 × Result)
  | [], prev,k,l => some ([],prev,k,l)
  | name::todo, prev,k,l => do
    let (b,next,j,tail) ← sample "sumcheck".toUTF8 name prev k ByteArray.empty l
    let z ← ChallengeFrames.read b
    let (zs,out) ← scan todo next j tail
    return (z::zs,out)

theorem step {name : ByteArray} {todo : List ByteArray} {prev : Block} {k : ℕ}
    {l : Tape} {vs : List E16} {result : Result} :
    scan (name::todo) prev k l = some (vs,result) ↔
      ∃ z zs next j tail, vs = z::zs ∧
        sample "sumcheck".toUTF8 name prev k ByteArray.empty l = some (word z,next,j,tail) ∧
        scan todo next j tail = some (zs,result) := by
  rw [scan]
  simp only [bind,Option.bind_eq_some_iff]
  constructor
  · rintro ⟨⟨b,next,j,tail⟩,ok,z,read,⟨zs,rest⟩,seen,eq⟩
    cases eq
    change ChallengeFrames.read b = some z at read
    rw [ChallengeFrames.canonical read] at ok
    exact ⟨z,zs,next,j,tail,rfl,ok,seen⟩
  · rintro ⟨z,zs,next,j,tail,rfl,ok,seen⟩
    exact ⟨(word z,next,j,tail),ok,z,ChallengeFrames.encoded z,(zs,result),seen,rfl⟩

theorem checked (names : List ByteArray) (vs : List E16) (prev : Block) (k : ℕ)
    (l : Tape) (result : Result) :
    scan names prev k l = some (vs,result) ↔
      MixStream.check names (vs.map word) prev k l = some result := by
  induction names generalizing vs prev k l with
  | nil => cases vs <;> simp [scan,MixStream.check]
  | cons name todo ih =>
    rw [step]
    cases vs with
    | nil => simp [MixStream.check]
    | cons z zs =>
      rw [List.map_cons,MixStream.step]
      simp only [List.cons.injEq,ih]
      constructor
      · rintro ⟨_,_,n,i,t,⟨rfl,rfl⟩,s,e⟩
        exact ⟨n,i,t,s,e⟩
      · rintro ⟨n,i,t,s,e⟩
        exact ⟨z,zs,n,i,t,⟨rfl,rfl⟩,s,e⟩

variable {rows positions : ℕ}

def index : Challenges rows (Fin positions) → ℕ
  | .inl r => r.val
  | .inr (.inl p) => rows + p.val
  | .inr (.inr g) => rows + positions + g.val

theorem atIndex {i : ℕ} (h : i < (MixGrammar.order rows positions).length) :
    index (MixGrammar.order rows positions)[i] = i := by
  unfold MixGrammar.order at *
  by_cases a : i < rows+positions
  · rw [List.getElem_append_left (by simpa using a)]
    by_cases b : i < rows
    · rw [List.getElem_append_left (by simpa using b),List.getElem_map,List.getElem_finRange]
      rfl
    · rw [List.getElem_append_right (by simpa using le_of_not_gt b),List.getElem_map,
        List.getElem_finRange,index]
      simp only [Fin.val_cast,List.length_map,List.length_finRange]
      omega
  · rw [List.getElem_append_right (by simpa using le_of_not_gt a),List.getElem_map,
      List.getElem_finRange,index]
    simp only [Fin.val_cast,List.length_append,List.length_map,List.length_finRange]
    omega

def assignment (rows positions : ℕ) (vs : List E16) : Challenges rows (Fin positions) → E16 :=
  let a := vs.toArray
  fun i => a[index i]?.getD 0

theorem ordered {vs : List E16} (count : vs.length = rows+positions+14) :
    (MixGrammar.order rows positions).map (assignment rows positions vs) = vs := by
  refine List.ext_getElem (by rw [List.length_map,MixGrammar.length,count]) ?_
  intro i _ h
  rw [List.getElem_map]
  simp only [assignment,atIndex,List.getElem?_toArray,List.getElem?_eq_getElem h,Option.getD_some]

theorem assigned {lo k : ℕ} {vs : List E16} {prev : Block} {l : Tape} {result : Result}
    (ok : scan (schedule lo rows positions) prev k l = some (vs,result)) :
    MixStream.check (schedule lo rows positions)
      (MixReplay.values (assignment rows positions vs) (MixGrammar.order rows positions))
      prev k l = some result := by
  have sent := (checked _ _ _ _ _ _).mp ok
  have len := MixStream.length sent
  rw [MixStream.count,List.length_map] at len
  have eq := congrArg (List.map word) (ordered (rows:=rows) (positions:=positions) len.symm)
  rw [List.map_map] at eq
  rw [← eq] at sent
  exact sent

theorem unique (x : Challenges rows (Fin positions) → E16) :
    assignment rows positions ((MixGrammar.order rows positions).map x) = x := by
  let vs := (MixGrammar.order rows positions).map x
  have count : vs.length = rows+positions+14 := by rw [List.length_map,MixGrammar.length]
  have eq := ordered (rows:=rows) (positions:=positions) count
  funext i
  exact List.map_inj_left.mp eq i (MixGrammar.all i)

end
end MixInputs
