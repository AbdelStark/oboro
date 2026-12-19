import CallPair

/-! Build the product point and coordinates, with each transmitted
message absorbed before the corresponding challenge. -/
namespace ProductHash
open FieldStream (Block Tape)
open QueryStream (Hash replay)
open CallPair
section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192

abbrev Pairs := List (ByteArray × ByteArray)
variable {hash : Hash} {pairs : Pairs} {q z terminal : ByteArray}
    {zs : List ByteArray} {prev last : Block} {n k fuel : Nat} {log tail : Tape}

def rounds (hash : Hash) : Pairs → Source (List ByteArray)
  | [] => CallPair.nil []
  | (a,b)::rest =>
    before (send hash "data".toUTF8 "indexed-round".toUTF8 a)
      (before (send hash "data".toUTF8 "indexed-round".toUTF8 b)
        (pair List.cons (take hash "sumcheck".toUTF8 "indexed-coordinate".toUTF8)
          (rounds hash rest)))

theorem width (ok : rounds hash pairs fuel prev n = some (zs,last,k,log)) :
    pairs.length = zs.length := by
  induction pairs generalizing fuel prev n zs log with
  | nil => cases ok; rfl
  | cons ab rest ih =>
    obtain ⟨a,b⟩ := ab
    rw [rounds] at ok
    simp only [before,pair,bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨_,u,i,s⟩,_,⟨xs,h,k,r⟩,⟨⟨_,v,j,t⟩,_,⟨ys,w,m,p⟩,⟨⟨x,g,d,y⟩,_,
      ⟨values,f,c,e⟩,walk,eq⟩,eq'⟩,eq''⟩ := ok
    cases eq
    cases eq'
    cases eq''
    exact congrArg Nat.succ (ih walk)

theorem agreed (len : pairs.length = zs.length) :
    Agrees hash (rounds hash pairs) zs (ProductStream.rounds pairs zs) := by
  induction pairs generalizing zs with
  | nil =>
    cases zs with
    | nil => exact empty _ _
    | cons => contradiction
  | cons ab rest ih =>
    obtain ⟨a,b⟩ := ab
    cases zs with
    | nil => contradiction
    | cons x xs =>
      exact leading (sent ..) (leading (sent ..) (linked (taken ..)
        (ih (Nat.succ.inj len)) List.cons fun _ _ h => List.cons.inj h))

def issue (hash : Hash) (q : ByteArray) (pairs : Pairs) (terminal : ByteArray) :
    Source (ByteArray × List ByteArray) :=
  before (send hash "data".toUTF8 "indexed-polynomial".toUTF8 q)
    (pair Prod.mk (take hash "sumcheck".toUTF8 "indexed-point".toUTF8)
      (after (rounds hash pairs) (send hash "data".toUTF8 "indexed-terminal".toUTF8 terminal)))

theorem product (len : pairs.length = zs.length) :
    Agrees hash (issue hash q pairs terminal) (z,zs)
      (ProductStream.check q z pairs zs terminal) :=
  leading (sent ..) (linked (taken ..) (trailing (agreed len) (sent ..))
    Prod.mk fun _ _ h => Prod.mk.inj h)

theorem generated (ok : issue hash q pairs terminal fuel prev n =
    some ((z,zs),last,k,log)) :
    pairs.length = zs.length ∧ log.length ≤ fuel ∧ n+log.length = k ∧
    replay hash log = true ∧
    ∀ suffix, ProductStream.check q z pairs zs terminal prev n (log++suffix) =
      some (last,k,suffix) := by
  have len : pairs.length = zs.length := by
    simp only [issue,before,after,pair,bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨_,u,i,s⟩,_,⟨xs,h,k,r⟩,⟨⟨_,v,j,t⟩,_,⟨ys,w,m,p⟩,⟨⟨values,g,d,y⟩,
      walk,⟨_,f,c,e⟩,_,eq⟩,eq'⟩,eq''⟩ := ok
    have size := width walk
    cases eq
    cases eq'
    cases eq''
    exact size
  exact ⟨len,(product len).generated ok⟩

end
end ProductHash
