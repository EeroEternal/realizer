# Reference asset ID convention

Reference assets use a namespace that describes where the image comes from.
Namespaces are never overloaded.

| ID form | Meaning | Persisted in `reference_assets` |
|---|---|---|
| `character:<character_id>:<view_id>` | Character reference view | yes |
| `scene:<scene_index>:<image_id>` | Scene reference image | yes |
| `frame:<shot_id>:<label>` | Frame extracted from a generated shot video | yes |
| `shot:<shot_id>:first` | Earlier shot's first keyframe, resolved at runtime | no |
| `shot:<shot_id>:last` | Earlier shot's last keyframe/selected video frame, resolved at runtime | no |

`shot:` is reserved for the synthetic first/last frame references. A persisted
frame extracted from a video must use `frame:`. Code must test synthetic IDs with
`is_synthetic_shot_reference()` instead of `id.startswith("shot:")`.
