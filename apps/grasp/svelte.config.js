import adapter from '@sveltejs/adapter-static';

/** @type {import('@sveltejs/kit').Config} */
const config = {
  // fail on svelte compiler warnings (unused css, accessibility, ...)
  onwarn: (warning) => {
    throw new Error(`${warning.filename}:${warning.start?.line}: ${warning.message}`);
  },
  kit: {
    adapter: adapter({
      strict: false
    }),
    paths: {
      relative: true
    },
    prerender: {
      handleHttpError: 'warn'
    }
  }
};

export default config;
