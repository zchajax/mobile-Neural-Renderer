#import <UIKit/UIKit.h>
#import <QuartzCore/CAMetalLayer.h>
#include "platform/ios_bridge.h"

@interface MNRMetalView : UIView
@end

@implementation MNRMetalView
+ (Class)layerClass {
    return [CAMetalLayer class];
}
@end

@interface MNRViewController : UIViewController {
    void *_renderer;
    CADisplayLink *_displayLink;
}
@end

@implementation MNRViewController

- (void)loadView {
    self.view = [[MNRMetalView alloc] initWithFrame:[[UIScreen mainScreen] bounds]];
    self.view.multipleTouchEnabled = YES;
    self.view.contentScaleFactor = [[UIScreen mainScreen] nativeScale];
}

- (void)viewDidLoad {
    [super viewDidLoad];

    CAMetalLayer *metalLayer = (CAMetalLayer *)self.view.layer;
    CGFloat scale = self.view.contentScaleFactor;
    uint32_t width = (uint32_t)(self.view.bounds.size.width * scale);
    uint32_t height = (uint32_t)(self.view.bounds.size.height * scale);
    metalLayer.drawableSize = CGSizeMake(width, height);

    NSString *resPath = [[NSBundle mainBundle] resourcePath];
    NSString *docPath = [NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES) firstObject];

    _renderer = mnr_ios_create((__bridge void *)metalLayer, width, height,
                               [resPath UTF8String], [docPath UTF8String]);

    _displayLink = [CADisplayLink displayLinkWithTarget:self selector:@selector(onFrame:)];
    [_displayLink addToRunLoop:[NSRunLoop mainRunLoop] forMode:NSDefaultRunLoopMode];
}

- (void)viewDidLayoutSubviews {
    [super viewDidLayoutSubviews];
    if (_renderer) {
        CGFloat scale = self.view.contentScaleFactor;
        uint32_t width = (uint32_t)(self.view.bounds.size.width * scale);
        uint32_t height = (uint32_t)(self.view.bounds.size.height * scale);
        ((CAMetalLayer *)self.view.layer).drawableSize = CGSizeMake(width, height);
        mnr_ios_resize(_renderer, width, height);
    }
}

- (void)onFrame:(CADisplayLink *)link {
    if (_renderer) {
        mnr_ios_render_frame(_renderer);
    }
}

- (void)dispatchTouches:(NSSet<UITouch *> *)touches action:(int)action {
    if (!_renderer) return;
    CGFloat scale = self.view.contentScaleFactor;
    for (UITouch *touch in touches) {
        CGPoint pt = [touch locationInView:self.view];
        uint64_t ptrId = (uint64_t)(__bridge void *)touch;
        mnr_ios_touch_event(_renderer, ptrId, action, (float)(pt.x * scale), (float)(pt.y * scale));
    }
}

- (void)touchesBegan:(NSSet<UITouch *> *)touches withEvent:(UIEvent *)event {
    [self dispatchTouches:touches action:0];
}

- (void)touchesMoved:(NSSet<UITouch *> *)touches withEvent:(UIEvent *)event {
    [self dispatchTouches:touches action:1];
}

- (void)touchesEnded:(NSSet<UITouch *> *)touches withEvent:(UIEvent *)event {
    [self dispatchTouches:touches action:2];
}

- (void)touchesCancelled:(NSSet<UITouch *> *)touches withEvent:(UIEvent *)event {
    [self dispatchTouches:touches action:2];
}

- (void)dealloc {
    [_displayLink invalidate];
    if (_renderer) {
        mnr_ios_destroy(_renderer);
        _renderer = nullptr;
    }
}

@end
