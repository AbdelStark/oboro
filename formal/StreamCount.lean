import DrawStream
import MixStream
import PanelStream

/-! Count consumed records independently of the answers' distribution.
The last index read enforces the counter cap even after field retries. -/
namespace StreamCount
open FieldStream (Block Tape)
open ProductStream (absorb draw)
section
set_option maxHeartbeats 600000
set_option maxRecDepth 8192

variable {h last : Block} {n k : Nat} {l t : Tape}

theorem sampled {domain label pending value : ByteArray}
    (ok : FieldStream.sample domain label h n pending l = some (value,last,k,t)) :
    l.length+n = k+t.length := by
  induction l generalizing h n pending with
  | nil => simp [FieldStream.sample] at ok
  | cons p tail ih =>
    obtain ⟨x,b⟩ := p
    rw [FieldStream.sample] at ok
    split at ok
    · dsimp only at ok
      split at ok
      · have := ih ok
        rw [List.length_cons]
        omega
      · cases ok
        rw [List.length_cons]
        omega
    · contradiction

theorem absorbed {tag label value : ByteArray} (ok : absorb tag label value h n l = some (last,k,t)) :
    l.length+n = k+t.length := by
  obtain ⟨_,rfl,rfl⟩ := ProductStream.absorbed.mp ok
  rw [List.length_cons]
  omega

theorem drawn {domain label value : ByteArray} (ok : draw domain label value h n l = some (last,k,t)) :
    l.length+n = k+t.length := sampled (ProductStream.drawn.mp ok)

theorem mixed {names values : List ByteArray}
    (ok : MixStream.check names values h n l = some (last,k,t)) :
    l.length+n = k+t.length := by
  induction names generalizing values h n l with
  | nil =>
    cases values with
    | nil => rw [MixStream.check] at ok; cases ok; omega
    | cons => simp [MixStream.check] at ok
  | cons _ names ih =>
    cases values with
    | nil => simp [MixStream.check] at ok
    | cons =>
      obtain ⟨b,i,r,read,rest⟩ := MixStream.step.mp ok
      have := sampled read
      have := ih rest
      omega

theorem rounds {pairs : List (ByteArray × ByteArray)} {zs : List ByteArray}
    (ok : ProductStream.rounds pairs zs h n l = some (last,k,t)) :
    l.length+n = k+t.length := by
  induction pairs generalizing zs h n l with
  | nil =>
    cases zs with
    | nil => rw [ProductStream.rounds] at ok; cases ok; omega
    | cons => simp [ProductStream.rounds] at ok
  | cons pair pairs ih =>
    obtain ⟨a,b⟩ := pair
    cases zs with
    | nil => simp [ProductStream.rounds] at ok
    | cons =>
      simp only [ProductStream.rounds,bind,Option.bind_eq_some_iff] at ok
      obtain ⟨⟨u,i,r⟩,one,⟨v,j,s⟩,two,⟨w,m,p⟩,three,rest⟩ := ok
      have := absorbed one
      have := absorbed two
      have := drawn three
      have := ih rest
      dsimp only at *
      omega

theorem product {q z y : ByteArray} {pairs : List (ByteArray × ByteArray)} {zs : List ByteArray}
    (ok : ProductStream.check q z pairs zs y h n l = some (last,k,t)) :
    l.length+n = k+t.length := by
  simp only [ProductStream.check,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨u,i,r⟩,one,⟨v,j,s⟩,two,⟨w,m,p⟩,three,four⟩ := ok
  have := absorbed one
  have := drawn two
  have := rounds three
  have := absorbed four
  dsimp only at *
  omega

theorem batch {ws : List ByteArray} {i : Nat}
    (ok : FoldStream.batch ws i h n l = some (last,k,t)) :
    l.length+n = k+t.length := by
  induction ws generalizing i h n l with
  | nil => rw [FoldStream.batch] at ok; cases ok; omega
  | cons _ _ ih =>
    simp only [FoldStream.batch,bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨u,j,r⟩,one,rest⟩ := ok
    have := drawn one
    have := ih rest
    dsimp only at *
    omega

theorem folded {ws : List (ByteArray × ByteArray)} {i : Nat}
    (ok : FoldStream.rounds ws i h n l = some (last,k,t)) :
    l.length+n = k+t.length := by
  induction ws generalizing i h n l with
  | nil => rw [FoldStream.rounds] at ok; cases ok; omega
  | cons pair _ ih =>
    obtain ⟨a,b⟩ := pair
    simp only [FoldStream.rounds,bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨u,j,r⟩,one,⟨v,m,s⟩,two,rest⟩ := ok
    have := absorbed one
    have := drawn two
    have := ih rest
    dsimp only at *
    omega

theorem indexed {i : Fin 4} {root : Block} {xs : List Nat}
    (ok : FoldStream.read i root h n l = some (xs,last,k,t)) :
    l.length+n = k+t.length ∧ k < 2^64 := by
  simp only [FoldStream.read,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨ys,b,r⟩,read,done⟩ := ok
  simp only [pure,Option.some.injEq,Prod.mk.injEq] at done
  obtain ⟨rfl,rfl,rfl,rfl⟩ := done
  have cap := (IndexStream.first read).1
  have len := (IndexStream.consumed read).2.1
  dsimp only at *
  omega

theorem level {i : Fin 3} {step : FoldStream.Step} {xs : List Nat}
    (ok : FoldStream.level i step h n l = some (xs,last,k,t)) :
    l.length+n = k+t.length := by
  obtain ⟨_,_,a,j,r,b,m,s,c,p,u,one,two,three,four⟩ := FoldStream.consumed ok
  have := (indexed one).1
  have := absorbed two
  have := batch three
  have := folded four
  omega

theorem terminal {a b c : FoldStream.Step} {root : Block} {ds : DrawStream.Draws}
    (ok : DrawStream.scan a b c root h n l = some (ds,last,k)) :
    l.length+n = k ∧ k < 2^64 := by
  obtain ⟨u,i,s,v,j,r,w,m,p,one,two,three,four⟩ :=
    FoldStream.connected (DrawStream.folded ok)
  have := level one
  have := level two
  have := level three
  obtain ⟨eq,cap⟩ := indexed four
  rw [List.length_nil] at eq
  omega

theorem panels (d : PanelStream.Tile) {ps : List PanelStream.Panel}
    {requests : List PrefixStream.Request} (ok : PanelStream.links requests ps = true) (i : Nat) :
    (PanelStream.calls d i ps).length = 3*requests.length + (requests.map (·.2.2)).sum := by
  induction requests generalizing ps i with
  | nil =>
    cases ps <;> simp_all [PanelStream.links,PanelStream.calls]
  | cons request requests ih =>
    obtain ⟨x,y,n⟩ := request
    cases ps with
    | nil => simp [PanelStream.links] at ok
    | cons p ps =>
      simp only [PanelStream.links,Bool.and_eq_true,decide_eq_true_eq] at ok
      have := ih ok.2 (i+1)
      simp only [PanelStream.calls,PanelStream.messages,List.length_append,List.length_cons,
        List.length_map,List.map_cons,List.sum_cons,ok.1.1]
      omega

theorem consumed {pre c result root : Block} {s m : Nat} {rest calls remaining : Tape}
    {names values zs : List ByteArray} {q z y : ByteArray} {pairs : List (ByteArray × ByteArray)}
    {a b d : FoldStream.Step} {ds : DrawStream.Draws}
    (init : l.length = 331 + calls.length)
    (mix : MixStream.check names values pre 330 calls = some (c,s,rest))
    (prod : ProductStream.check q z pairs zs y c s rest = some (result,m,remaining))
    (scan : DrawStream.scan a b d root result m remaining = some (ds,last,k)) :
    l.length = k+1 ∧ l.length ≤ 2^64 := by
  have := mixed mix
  have := product prod
  have := terminal scan
  omega

end
end StreamCount
