project('glibformer', 'c',
  version: '0.1.0',
  default_options: ['warning_level=3', 'c_std=c11'])

glib_dep = dependency('glib-2.0')
gobj_dep = dependency('gobject-2.0')

src = files('main.c', 'glibformer.c')

executable('glibformer-demo',
  src,
  dependencies: [glib_dep, gobj_dep],
  link_args: ['-lm'],
  install: false)
