//! A map from entities to values, for what a frame looks up for every one of
//! thousands of characters.
//!
//! A hash map costs a cache miss or two a lookup once its values are large or
//! many. Here an entity's index leads straight to its value, and the values
//! lie side by side in the order they came, so a pass over a crowd that looks
//! each one up in several maps reads memory in order. Memory: 4 bytes an
//! entity index up to the highest one held, 12 bytes and the value for each
//! entity held.

use pulsar_scenedb::Entity;
use rayon::prelude::*;

const NONE: u32 = u32::MAX;

/// See the module docs. Iteration is in no particular order.
pub(crate) struct EntityMap<T> {
    /// By entity index: where its value is.
    heads: Vec<u32>,
    keys: Vec<Entity>,
    values: Vec<T>,
    /// By place: the next value held under the same index. Two entities share
    /// an index when one was despawned and its index given to the other before
    /// the map's owner heard of the first.
    links: Vec<u32>,
}

impl<T> Default for EntityMap<T> {
    fn default() -> Self {
        Self {
            heads: Vec::new(),
            keys: Vec::new(),
            values: Vec::new(),
            links: Vec::new(),
        }
    }
}

impl<T> EntityMap<T> {
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    fn place(&self, entity: &Entity) -> Option<usize> {
        let mut at = *self.heads.get(entity.index() as usize)?;
        while at != NONE {
            if self.keys[at as usize] == *entity {
                return Some(at as usize);
            }
            at = self.links[at as usize];
        }
        None
    }

    pub fn contains_key(&self, entity: &Entity) -> bool {
        self.place(entity).is_some()
    }

    pub fn get(&self, entity: &Entity) -> Option<&T> {
        self.place(entity).map(|at| &self.values[at])
    }

    pub fn get_mut(&mut self, entity: &Entity) -> Option<&mut T> {
        self.place(entity).map(|at| &mut self.values[at])
    }

    pub fn insert(&mut self, entity: Entity, value: T) -> Option<T> {
        if let Some(held) = self.get_mut(&entity) {
            return Some(std::mem::replace(held, value));
        }
        self.push(entity, value);
        None
    }

    /// The value of `entity`, the default one if it had none.
    pub fn or_default(&mut self, entity: Entity) -> &mut T
    where
        T: Default,
    {
        let at = self
            .place(&entity)
            .unwrap_or_else(|| self.push(entity, T::default()));
        &mut self.values[at]
    }

    fn push(&mut self, entity: Entity, value: T) -> usize {
        let index = entity.index() as usize;
        if index >= self.heads.len() {
            self.heads.resize((index + 1).next_power_of_two(), NONE);
        }
        let at = self.keys.len();
        self.keys.push(entity);
        self.values.push(value);
        self.links.push(self.heads[index]);
        self.heads[index] = at as u32;
        at
    }

    pub fn remove(&mut self, entity: &Entity) -> Option<T> {
        let at = self.place(entity)?;
        *self.link_to(at) = self.links[at];
        let last = self.keys.len() - 1;
        if at != last {
            // The last value takes the free place.
            *self.link_to(last) = at as u32;
        }
        self.keys.swap_remove(at);
        self.links.swap_remove(at);
        Some(self.values.swap_remove(at))
    }

    /// What leads to the value at `at`: its index's head, or the link of the
    /// one before it.
    fn link_to(&mut self, at: usize) -> &mut u32 {
        let head = self.keys[at].index() as usize;
        if self.heads[head] as usize == at {
            return &mut self.heads[head];
        }
        let mut before = self.heads[head] as usize;
        while self.links[before] as usize != at {
            before = self.links[before] as usize;
        }
        &mut self.links[before]
    }

    pub fn retain(&mut self, mut keep: impl FnMut(&Entity, &mut T) -> bool) {
        // From the end: a removal moves only values already looked at.
        for at in (0..self.keys.len()).rev() {
            let entity = self.keys[at];
            if !keep(&entity, &mut self.values[at]) {
                self.remove(&entity);
            }
        }
    }

    /// What `each` says of every value held of the entities `asked` names, and
    /// of what is given with each, `together` values at a time on every core. One
    /// named twice is asked once. The answers are in no particular order, in a
    /// list for each `together`.
    pub fn par_each<A: Copy + Send + Sync, R: Send>(
        &mut self,
        asked: impl IntoIterator<Item = (Entity, A)>,
        together: usize,
        each: impl Fn(&Entity, &mut T, A) -> R + Sync,
    ) -> Vec<Vec<R>>
    where
        T: Send,
    {
        let asked = asked.into_iter();
        let mut places: Vec<(usize, A)> = asked
            .filter_map(|(entity, with)| Some((self.place(&entity)?, with)))
            .collect();
        // A whole crowd is named in the order it is held already.
        places.sort_unstable_by_key(|(at, _)| *at);
        places.dedup_by_key(|(at, _)| *at);
        let (keys, mut rest, mut first) = (&self.keys, &mut self.values[..], 0);
        let mut parts = Vec::new();
        for places in places.chunks(together) {
            let end = places[places.len() - 1].0 + 1;
            let (values, after) = rest.split_at_mut(end - first);
            parts.push((places, first, values));
            (rest, first) = (after, end);
        }
        let part = |(places, first, values): (&[(usize, A)], usize, &mut [T])| {
            let one = |&(at, with): &(usize, A)| each(&keys[at], &mut values[at - first], with);
            places.iter().map(one).collect()
        };
        // Not worth waking another core.
        if parts.len() == 1 {
            return parts.into_iter().map(part).collect();
        }
        parts.into_par_iter().map(part).collect()
    }

    /// The entities, in the order of [`Self::iter_mut`].
    pub fn keys(&self) -> &[Entity] {
        &self.keys
    }

    pub fn values(&self) -> std::slice::Iter<'_, T> {
        self.values.iter()
    }

    pub fn values_mut(&mut self) -> std::slice::IterMut<'_, T> {
        self.values.iter_mut()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&Entity, &T)> {
        self.keys.iter().zip(&self.values)
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (&Entity, &mut T)> {
        self.keys.iter().zip(&mut self.values)
    }

    pub fn par_iter_mut(&mut self) -> impl IndexedParallelIterator<Item = (&Entity, &mut T)>
    where
        T: Send,
    {
        self.keys.par_iter().zip(&mut self.values)
    }
}

#[cfg(test)]
mod tests {
    use super::EntityMap;
    use pulsar_scenedb::{Entity, World};
    use std::collections::HashMap;

    /// Every operation in a long mixed run answers as a hash map does, with
    /// entities whose indices were used before still held.
    #[test]
    fn it_answers_as_a_hash_map() {
        let mut world = World::new();
        let mut entities: Vec<Entity> = (0..64).map(|_| world.spawn()).collect();
        for at in (0..64).step_by(3) {
            world.despawn(entities[at]);
        }
        let reused: Vec<Entity> = (0..22).map(|_| world.spawn()).collect();
        assert!(
            reused
                .iter()
                .any(|new| entities.iter().any(|old| old.index() == new.index())),
            "an index is used again"
        );
        entities.extend(reused);

        let (mut map, mut model) = (EntityMap::default(), HashMap::new());
        let mut state = 7u32;
        for step in 0..20_000u32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let entity = entities[(state >> 16) as usize % entities.len()];
            match (state >> 8) % 5 {
                0 | 1 => assert_eq!(map.insert(entity, step), model.insert(entity, step)),
                2 => assert_eq!(map.remove(&entity), model.remove(&entity)),
                3 => {
                    *map.or_default(entity) += 1;
                    *model.entry(entity).or_default() += 1;
                }
                _ if step % 97 == 0 => {
                    map.retain(|_, value| *value % 3 != 0);
                    model.retain(|_, value| *value % 3 != 0);
                }
                _ => assert_eq!(map.get(&entity), model.get(&entity)),
            }
            assert_eq!(map.len(), model.len());
        }
        assert!(!map.is_empty());
        let held: HashMap<Entity, u32> = map.iter().map(|(e, v)| (*e, *v)).collect();
        assert_eq!(held, model);

        // Asked together: each once, however often it is named, and in place.
        let mut named: Vec<Entity> = entities.iter().rev().step_by(2).copied().collect();
        named.extend_from_within(..5);
        let add = |entity: &Entity, value: &mut u32, more: u32| {
            *value += more;
            (*entity, *value)
        };
        let more = |entity: &Entity| entity.index() + 1;
        let asked = named.iter().map(|entity| (*entity, more(entity)));
        let answers = map.par_each(asked, 3, add);
        let mut expected = HashMap::new();
        for entity in named {
            if let Some(value) = model.get(&entity) {
                expected.insert(entity, value + more(&entity));
            }
        }
        assert!(answers.iter().all(|part| part.len() <= 3) && answers.len() > 3);
        let answers: Vec<_> = answers.into_iter().flatten().collect();
        assert_eq!(answers.len(), expected.len());
        assert_eq!(answers.into_iter().collect::<HashMap<_, _>>(), expected);
        model.extend(expected);
        let held: HashMap<Entity, u32> = map.iter().map(|(e, v)| (*e, *v)).collect();
        assert_eq!(held, model);
        assert!(map.par_each([], 3, add).is_empty());
    }
}
